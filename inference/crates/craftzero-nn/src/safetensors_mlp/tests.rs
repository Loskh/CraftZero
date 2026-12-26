use super::*;
use safetensors::{
    Dtype,
    tensor::{TensorView, serialize},
};
use std::collections::HashMap;

type Shapes = HashMap<String, (Dtype, Vec<usize>)>;

fn fixture(
    change: impl FnOnce(&mut HashMap<String, String>, &mut Shapes),
) -> Result<SafetensorsMlp> {
    let mut meta: HashMap<_, _> = [
        ("schema", "cz-v4.1"),
        ("encoder", "C"),
        ("value_mode", "decomposed"),
        ("input_dim", "131"),
        ("hidden_dim", "4"),
        ("num_blocks", "1"),
        ("num_actions", "38"),
    ]
    .into_iter()
    .map(|(k, v)| (k.to_owned(), v.to_owned()))
    .collect();
    let mut shapes = Shapes::new();
    for (name, input, output) in [
        ("input_proj.0", FEATURE_DIM, 4),
        ("blocks.0.fc1", 4, 4),
        ("blocks.0.fc2", 4, 4),
        ("policy_head.0", 4, 2),
        ("policy_head.2", 2, NUM_ACTIONS),
        ("value_head.0", 4, 2),
        ("value_head.2", 2, 1),
        ("aux_head.0", 4, 2),
        ("aux_head.2", 2, 2),
        ("rem_steps_head.0", 4, 2),
        ("rem_steps_head.2", 2, 1),
    ] {
        shapes.insert(format!("{name}.weight"), (Dtype::F32, vec![output, input]));
        shapes.insert(format!("{name}.bias"), (Dtype::F32, vec![output]));
    }
    for name in ["input_proj.1", "blocks.0.norm", "final_norm"] {
        for field in ["weight", "bias"] {
            shapes.insert(format!("{name}.{field}"), (Dtype::F32, vec![4]));
        }
    }
    change(&mut meta, &mut shapes);
    let zeros = [0u8; 4 * 4 * FEATURE_DIM];
    let tensors = shapes.into_iter().map(|(name, (dtype, shape))| {
        let len = shape.iter().product::<usize>() * dtype.size();
        (name, TensorView::new(dtype, shape, &zeros[..len]).unwrap())
    });
    let bytes = serialize(tensors, &Some(meta)).unwrap();
    SafetensorsMlp::from_bytes(Path::new("test.safetensors"), &bytes)
}

#[test]
fn validates_metadata_and_layer_shapes() {
    let model = fixture(|_, _| {}).unwrap();
    assert_eq!(
        model.forward_batch(&[0.0; FEATURE_DIM * 2], 2).p_success,
        [0.5; 2]
    );
    for (key, value) in [
        ("value_mode", "scalar"),
        ("hidden_dim", "8"),
        ("num_blocks", "2"),
        ("step_penalty", "NaN"),
        ("max_remaining_steps_scale", "0"),
    ] {
        assert!(
            fixture(|meta, _| {
                meta.insert(key.into(), value.into());
            })
            .is_err()
        );
    }
    for (name, shape) in [
        ("input_proj.0.weight", vec![FEATURE_DIM, 4]),
        ("input_proj.1.bias", vec![2, 2]),
        ("blocks.0.fc1.weight", vec![4, 3]),
        ("blocks.0.fc2.bias", vec![1, 4]),
        ("blocks.0.norm.weight", vec![5]),
        ("final_norm.weight", vec![1, 4]),
        ("policy_head.0.weight", vec![2, 3]),
        ("value_head.2.weight", vec![2, 1]),
        ("aux_head.2.bias", vec![1]),
        ("rem_steps_head.2.weight", vec![1, 3]),
    ] {
        let result = fixture(|_, shapes| {
            shapes.get_mut(name).unwrap().1 = shape;
        });
        assert!(result.err().unwrap().to_string().contains(name));
    }
    assert!(
        fixture(|_, shapes| {
            shapes.get_mut("final_norm.bias").unwrap().0 = Dtype::I32;
        })
        .is_err()
    );
}

#[test]
#[ignore = "Set CRAFTZERO_RELEASE_MODEL to v1.0.0 exit44_soup.safetensors"]
fn loads_release_weights() {
    let model = SafetensorsMlp::load(std::env::var_os("CRAFTZERO_RELEASE_MODEL").unwrap()).unwrap();
    assert_eq!(
        model.model_info().sha256,
        "98a499591031e8ea509fdd6dde1a6556e2fc12c9879144ad5c4a2ec7b8c7a918"
    );
    let out = model.forward_batch(&[0.0; FEATURE_DIM], 1);
    assert_eq!(out.policy_logits.len(), NUM_ACTIONS);
    assert!(out.policy_logits.iter().all(|x| x.is_finite()));
}
