use std::io::{Read, Write};

use raphael_sim::{ActionMask, Effects, Settings, SimulationState};

use crate::SolverSettings;
use crate::utils::ParetoValue;

pub const CACHE_MAGIC: &[u8; 8] = b"CZSC0002";

#[inline]
pub fn write_u8<W: Write>(w: &mut W, v: u8) -> std::io::Result<()> {
    w.write_all(&[v])
}

#[inline]
pub fn read_u8<R: Read>(r: &mut R) -> std::io::Result<u8> {
    let mut b = [0u8; 1];
    r.read_exact(&mut b)?;
    Ok(b[0])
}

#[inline]
pub fn write_u16<W: Write>(w: &mut W, v: u16) -> std::io::Result<()> {
    w.write_all(&v.to_le_bytes())
}

#[inline]
pub fn read_u16<R: Read>(r: &mut R) -> std::io::Result<u16> {
    let mut b = [0u8; 2];
    r.read_exact(&mut b)?;
    Ok(u16::from_le_bytes(b))
}

#[inline]
pub fn write_u32<W: Write>(w: &mut W, v: u32) -> std::io::Result<()> {
    w.write_all(&v.to_le_bytes())
}

#[inline]
pub fn read_u32<R: Read>(r: &mut R) -> std::io::Result<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}

#[inline]
pub fn write_u64<W: Write>(w: &mut W, v: u64) -> std::io::Result<()> {
    w.write_all(&v.to_le_bytes())
}

#[inline]
pub fn read_u64<R: Read>(r: &mut R) -> std::io::Result<u64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}

#[inline]
pub fn write_opt_u16<W: Write>(w: &mut W, v: Option<u16>) -> std::io::Result<()> {
    match v {
        Some(x) => {
            write_u8(w, 1)?;
            write_u16(w, x)
        }
        None => write_u8(w, 0),
    }
}

#[inline]
pub fn read_opt_u16<R: Read>(r: &mut R) -> std::io::Result<Option<u16>> {
    match read_u8(r)? {
        0 => Ok(None),
        1 => Ok(Some(read_u16(r)?)),
        other => Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("invalid Option<u16> tag: {other}"),
        )),
    }
}

#[inline]
pub fn write_opt_u8<W: Write>(w: &mut W, v: Option<u8>) -> std::io::Result<()> {
    match v {
        Some(x) => {
            write_u8(w, 1)?;
            write_u8(w, x)
        }
        None => write_u8(w, 0),
    }
}

#[inline]
pub fn read_opt_u8<R: Read>(r: &mut R) -> std::io::Result<Option<u8>> {
    match read_u8(r)? {
        0 => Ok(None),
        1 => Ok(Some(read_u8(r)?)),
        other => Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("invalid Option<u8> tag: {other}"),
        )),
    }
}

pub fn write_header<W: Write>(
    w: &mut W,
    settings: SolverSettings,
    extra_cp_headroom: u16,
    disable_iq_quality_lut: bool,
) -> std::io::Result<()> {
    w.write_all(CACHE_MAGIC)?;
    let s = settings.simulator_settings;
    write_u16(w, s.max_cp)?;
    write_u16(w, s.max_durability)?;
    write_u16(w, s.max_progress)?;
    write_u16(w, s.max_quality)?;
    write_u16(w, s.base_progress)?;
    write_u16(w, s.base_quality)?;
    write_u8(w, s.job_level)?;
    write_u64(w, s.allowed_actions.to_bits())?;
    write_u8(w, u8::from(s.adversarial))?;
    write_u8(w, u8::from(s.backload_progress))?;
    write_u8(w, s.stellar_steady_hand_charges)?;
    write_u8(w, u8::from(settings.allow_non_max_quality_solutions))?;
    write_u16(w, extra_cp_headroom)?;
    write_u8(w, u8::from(disable_iq_quality_lut))?;
    Ok(())
}

pub fn read_and_verify_header<R: Read>(
    r: &mut R,
    expected: SolverSettings,
    expected_headroom: u16,
    expected_disable_lut: bool,
) -> Result<(), String> {
    let mut magic = [0u8; 8];
    r.read_exact(&mut magic)
        .map_err(|e| format!("failed to read cache magic: {e}"))?;
    if &magic != CACHE_MAGIC {
        return Err("cache magic mismatch".to_string());
    }
    let read_settings = SolverSettings {
        simulator_settings: Settings {
            max_cp: read_u16(r).map_err(|e| e.to_string())?,
            max_durability: read_u16(r).map_err(|e| e.to_string())?,
            max_progress: read_u16(r).map_err(|e| e.to_string())?,
            max_quality: read_u16(r).map_err(|e| e.to_string())?,
            base_progress: read_u16(r).map_err(|e| e.to_string())?,
            base_quality: read_u16(r).map_err(|e| e.to_string())?,
            job_level: read_u8(r).map_err(|e| e.to_string())?,
            allowed_actions: ActionMask::from_bits(read_u64(r).map_err(|e| e.to_string())?),
            adversarial: read_u8(r).map_err(|e| e.to_string())? != 0,
            backload_progress: read_u8(r).map_err(|e| e.to_string())? != 0,
            stellar_steady_hand_charges: read_u8(r).map_err(|e| e.to_string())?,
        },
        allow_non_max_quality_solutions: read_u8(r).map_err(|e| e.to_string())? != 0,
    };
    let headroom = read_u16(r).map_err(|e| e.to_string())?;
    let disable_lut = read_u8(r).map_err(|e| e.to_string())? != 0;

    if read_settings.simulator_settings != expected.simulator_settings
        || read_settings.allow_non_max_quality_solutions != expected.allow_non_max_quality_solutions
        || headroom != expected_headroom
        || disable_lut != expected_disable_lut
    {
        return Err("cache header settings mismatch".to_string());
    }
    Ok(())
}

/// Write a slice of `ParetoValue` directly as packed little-endian bytes using a reusable scratch buffer.
pub fn write_pareto_bulk<W: Write>(
    w: &mut W,
    slice: &[ParetoValue],
    scratch: &mut Vec<u8>,
) -> std::io::Result<()> {
    scratch.clear();
    scratch.reserve(slice.len() * 4);
    for &pv in slice {
        scratch.extend_from_slice(&pv.progress.to_le_bytes());
        scratch.extend_from_slice(&pv.quality.to_le_bytes());
    }
    w.write_all(scratch)
}

/// Read `count` `ParetoValue`s directly into a single contiguous slice (`dst.len() == count`)
/// using a 1 MB reusable chunk buffer (zero per-slot allocations).
pub fn read_pareto_bulk<R: Read>(r: &mut R, dst: &mut [ParetoValue]) -> std::io::Result<()> {
    const CHUNK_PVS: usize = 256 * 1024; // 1 MiB
    let mut raw = vec![0u8; dst.len().min(CHUNK_PVS) * 4];
    let mut offset = 0usize;
    while offset < dst.len() {
        let take = (dst.len() - offset).min(CHUNK_PVS);
        let byte_slice = &mut raw[..take * 4];
        r.read_exact(byte_slice)?;
        for (out, &chunk) in dst[offset..offset + take]
            .iter_mut()
            .zip(byte_slice.as_chunks::<4>().0.iter())
        {
            out.progress = u16::from_le_bytes([chunk[0], chunk[1]]);
            out.quality = u16::from_le_bytes([chunk[2], chunk[3]]);
        }
        offset += take;
    }
    Ok(())
}

pub fn write_opt_sim_state<W: Write>(w: &mut W, v: Option<SimulationState>) -> std::io::Result<()> {
    match v {
        None => write_u8(w, 0),
        Some(st) => {
            write_u8(w, 1)?;
            write_u16(w, st.cp)?;
            write_u16(w, st.durability)?;
            write_u16(w, st.progress)?;
            write_u16(w, st.quality)?;
            write_u16(w, st.unreliable_quality)?;
            write_u64(w, st.effects.into_bits())
        }
    }
}

pub fn read_opt_sim_state<R: Read>(r: &mut R) -> std::io::Result<Option<SimulationState>> {
    match read_u8(r)? {
        0 => Ok(None),
        1 => Ok(Some(SimulationState {
            cp: read_u16(r)?,
            durability: read_u16(r)?,
            progress: read_u16(r)?,
            quality: read_u16(r)?,
            unreliable_quality: read_u16(r)?,
            effects: Effects::from_bits(read_u64(r)?),
        })),
        other => Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("invalid Option<SimulationState> tag: {other}"),
        )),
    }
}
