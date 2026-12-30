use std::io::{Error, ErrorKind, Read, Write};

use raphael_sim::{ActionMask, Effects, Settings, SimulationState};

use crate::SolverSettings;

pub const CACHE_MAGIC: &[u8; 8] = b"CZSC0004";
pub const CACHE_ZSTD_LEVEL: i32 = 1;
pub const MAX_CACHE_BLOCK_BYTES: usize = 256 * 1024 * 1024;

#[inline]
pub fn invalid_data(msg: &str) -> Error {
    Error::new(ErrorKind::InvalidData, msg)
}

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
        other => Err(Error::new(
            ErrorKind::InvalidData,
            format!("invalid Option<u8> tag: {other}"),
        )),
    }
}

/// Fast prefix-coded `u16`:
/// - `0..240` -> 1 byte
/// - `240..4080` -> 2 bytes
/// - `4080..=65535` -> 3 bytes (`0xff`, le u16)
#[inline]
pub fn put_u16_fast(buf: &mut Vec<u8>, v: u16) {
    if v < 240 {
        buf.push(v as u8);
    } else if v < 4080 {
        let d = v - 240;
        buf.push(240 + (d >> 8) as u8);
        buf.push(d as u8);
    } else {
        buf.push(255);
        buf.extend_from_slice(&v.to_le_bytes());
    }
}

#[inline]
pub fn get_u16_fast(buf: &[u8], pos: &mut usize) -> std::io::Result<u16> {
    let Some(&b) = buf.get(*pos) else {
        return Err(invalid_data("unexpected eof in u16_fast"));
    };
    *pos += 1;
    if b < 240 {
        Ok(u16::from(b))
    } else if b < 255 {
        let Some(&lo) = buf.get(*pos) else {
            return Err(invalid_data("unexpected eof in u16_fast 2b"));
        };
        *pos += 1;
        Ok(240 + (u16::from(b - 240) << 8) + u16::from(lo))
    } else {
        let Some(bytes) = buf.get(*pos..*pos + 2) else {
            return Err(invalid_data("unexpected eof in u16_fast 3b"));
        };
        *pos += 2;
        Ok(u16::from_le_bytes([bytes[0], bytes[1]]))
    }
}

#[inline]
pub fn put_varint(buf: &mut Vec<u8>, mut v: u32) {
    while v >= 0x80 {
        buf.push((v as u8) | 0x80);
        v >>= 7;
    }
    buf.push(v as u8);
}

#[inline]
pub fn get_varint(buf: &[u8], pos: &mut usize) -> std::io::Result<u32> {
    let Some(&b0) = buf.get(*pos) else {
        return Err(invalid_data("unexpected eof in varint"));
    };
    *pos += 1;
    if b0 < 0x80 {
        return Ok(u32::from(b0));
    }
    let mut v = u32::from(b0 & 0x7f);
    let mut shift = 7u32;
    loop {
        if shift >= 35 {
            return Err(invalid_data("varint overflow"));
        }
        let Some(&b) = buf.get(*pos) else {
            return Err(invalid_data("unexpected eof in varint cont"));
        };
        *pos += 1;
        v |= u32::from(b & 0x7f) << shift;
        if b < 0x80 {
            return Ok(v);
        }
        shift += 7;
    }
}

#[inline]
pub fn get_u8_slice(buf: &[u8], pos: &mut usize) -> std::io::Result<u8> {
    let Some(&b) = buf.get(*pos) else {
        return Err(invalid_data("unexpected eof reading u8"));
    };
    *pos += 1;
    Ok(b)
}

#[inline]
pub fn get_u16_slice(buf: &[u8], pos: &mut usize) -> std::io::Result<u16> {
    let Some(s) = buf.get(*pos..*pos + 2) else {
        return Err(invalid_data("unexpected eof reading u16"));
    };
    *pos += 2;
    Ok(u16::from_le_bytes([s[0], s[1]]))
}

#[inline]
pub fn get_u32_slice(buf: &[u8], pos: &mut usize) -> std::io::Result<u32> {
    let Some(s) = buf.get(*pos..*pos + 4) else {
        return Err(invalid_data("unexpected eof reading u32"));
    };
    *pos += 4;
    Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

#[inline]
pub fn get_u64_slice(buf: &[u8], pos: &mut usize) -> std::io::Result<u64> {
    let Some(s) = buf.get(*pos..*pos + 8) else {
        return Err(invalid_data("unexpected eof reading u64"));
    };
    *pos += 8;
    Ok(u64::from_le_bytes([
        s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7],
    ]))
}

pub fn write_u16_dict<W: Write>(w: &mut W, dict: &[u16]) -> std::io::Result<()> {
    let len = u32::try_from(dict.len()).map_err(|_| invalid_data("u16 dict len overflow"))?;
    write_u32(w, len)?;
    let mut raw = Vec::with_capacity(dict.len() * 2);
    for &v in dict {
        raw.extend_from_slice(&v.to_le_bytes());
    }
    w.write_all(&raw)
}

pub fn read_u16_dict<R: Read>(r: &mut R) -> std::io::Result<Vec<u16>> {
    let len = read_u32(r)? as usize;
    if len > 65_536 {
        return Err(invalid_data("implausible u16 dict len"));
    }
    let mut raw = vec![0u8; len * 2];
    r.read_exact(&mut raw)?;
    let mut dict = Vec::with_capacity(len);
    for &chunk in raw.as_chunks::<2>().0 {
        dict.push(u16::from_le_bytes(chunk));
    }
    Ok(dict)
}

pub fn write_zstd_block<W: Write>(w: &mut W, raw: &[u8]) -> std::io::Result<()> {
    let ulen = u32::try_from(raw.len()).map_err(|_| invalid_data("zstd block len overflow"))?;
    let comp = zstd::bulk::compress(raw, CACHE_ZSTD_LEVEL)?;
    let clen =
        u32::try_from(comp.len()).map_err(|_| invalid_data("zstd compressed len overflow"))?;
    write_u32(w, ulen)?;
    write_u32(w, clen)?;
    w.write_all(&comp)
}

pub fn read_zstd_block_raw<R: Read>(r: &mut R) -> std::io::Result<(usize, Vec<u8>)> {
    let ulen = read_u32(r)? as usize;
    let clen = read_u32(r)? as usize;
    if ulen > MAX_CACHE_BLOCK_BYTES || clen > MAX_CACHE_BLOCK_BYTES {
        return Err(invalid_data("implausible zstd cache block size"));
    }
    let mut comp = vec![0u8; clen];
    r.read_exact(&mut comp)?;
    Ok((ulen, comp))
}

pub fn read_zstd_block<R: Read>(r: &mut R) -> std::io::Result<Vec<u8>> {
    let (ulen, comp) = read_zstd_block_raw(r)?;
    let dec = zstd::bulk::decompress(&comp, ulen)?;
    if dec.len() != ulen {
        return Err(invalid_data("zstd decompressed length mismatch"));
    }
    Ok(dec)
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
        other => Err(Error::new(
            ErrorKind::InvalidData,
            format!("invalid Option<SimulationState> tag: {other}"),
        )),
    }
}
