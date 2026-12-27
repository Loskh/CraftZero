fn main() {
    #[cfg(feature = "embedded")]
    {
        use flate2::{Compression, write::GzEncoder};
        use std::{env, fs::File, io, path::PathBuf};
        const SOURCE: &str = "../../../data/raphael_catalog.json";
        println!("cargo:rerun-if-changed={SOURCE}");
        let output = PathBuf::from(env::var_os("OUT_DIR").unwrap()).join("catalog.gz");
        let mut gzip = GzEncoder::new(File::create(output).unwrap(), Compression::best());
        io::copy(&mut File::open(SOURCE).unwrap(), &mut gzip).unwrap();
        gzip.finish().unwrap();
    }
}
