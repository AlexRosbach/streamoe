//! Warm tier: single experts copied to a faster disk.
//!
//! The per-layer fast dir ([`crate::riir::OpenConfig::fast_experts_dir`])
//! moves whole layer files. Routing is skewed, so a disk budget goes
//! further per expert: `tools/warm_experts.py` ranks experts by how
//! often they were read from disk (a profile saved by
//! [`crate::riir::RsCtx::save_disk_read_profile`]) and copies the top
//! ones into one file on the internal SSD:
//!
//! ```text
//! <fast_dir>/warm_experts/index.json   shape, slot stride, slot list
//! <fast_dir>/warm_experts/experts.bin  slot i at i * slot_stride
//! ```
//!
//! [`super::expert_io::ExpertFiles`] looks each disk read up here first
//! (after the RAM hot tier); a hit reads the slot, a miss reads the
//! layer file on the primary disk. Both disks then serve reads at the
//! same time, each behind its own [`super::io_limit::IoLimits`].
//!
//! Only the pread path (under a memory cap) uses it: the mmap path
//! maps whole layer files.

use std::fs::File;
use std::io;
use std::os::unix::fs::FileExt;
use std::path::Path;

/// Subdirectory of the fast dir holding the warm tier.
pub const WARM_DIR: &str = "warm_experts";
/// Index file name.
pub const INDEX_FILE: &str = "index.json";
/// Data file name.
pub const DATA_FILE: &str = "experts.bin";
/// Index format version this engine reads.
pub const INDEX_VERSION: u32 = 1;

/// `index.json`, as `tools/warm_experts.py` writes it.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct WarmIndex {
    /// [`INDEX_VERSION`].
    pub version: u32,
    /// Model shape the slots address.
    pub num_layers: usize,
    /// Experts per layer.
    pub num_experts: usize,
    /// Bytes per expert blob; must match the primary layer files.
    pub expert_size: usize,
    /// Bytes between slots in `experts.bin` (≥ `expert_size`).
    pub slot_stride: usize,
    /// Length of each primary layer file the copy was made from
    /// (`None` for layers absent at build time). A different length
    /// now means the copy is stale.
    pub layer_bytes: Vec<Option<u64>>,
    /// `[layer, expert]` per slot.
    pub slots: Vec<[u32; 2]>,
}

/// Errors opening a warm tier.
#[derive(Debug, thiserror::Error)]
pub enum WarmTierError {
    #[error("warm tier I/O: {0}")]
    Io(#[from] io::Error),
    #[error("warm tier index: {0}")]
    Index(#[from] serde_json::Error),
    #[error("warm tier does not match the model or the expert files: {0}")]
    Mismatch(String),
}

/// An open warm tier: the data file and a `(layer, expert) → slot`
/// table.
#[derive(Debug)]
pub struct WarmTier {
    file: File,
    /// `layer * num_experts + expert` → slot + 1 (0: not warm).
    slot_of: Vec<u32>,
    num_experts: usize,
    slot_stride: u64,
    expert_size: usize,
    /// Warm experts per layer.
    per_layer: Vec<u32>,
    slots: usize,
}

impl WarmTier {
    /// Open `<fast_dir>/warm_experts/` if it exists (`Ok(None)` if
    /// not). `primary_bytes[l]` is the current length of the primary
    /// layer file `l` (`None` if absent); `expert_size` is the size the
    /// primary files use (`None`: no layer file to compare with). Any
    /// disagreement with the index is an error,
    /// not a silent fallback: a stale copy would compute wrong output.
    pub fn open(
        fast_dir: &Path,
        num_layers: usize,
        num_experts: usize,
        expert_size: Option<usize>,
        primary_bytes: &[Option<u64>],
        nocache: bool,
    ) -> Result<Option<Self>, WarmTierError> {
        let dir = fast_dir.join(WARM_DIR);
        let index_path = dir.join(INDEX_FILE);
        if !index_path.exists() {
            return Ok(None);
        }
        let idx: WarmIndex = serde_json::from_slice(&std::fs::read(&index_path)?)?;
        let bad = |s: String| Err(WarmTierError::Mismatch(s));
        if idx.version != INDEX_VERSION {
            return bad(format!("index version {} (this engine reads {INDEX_VERSION})", idx.version));
        }
        if idx.num_layers != num_layers || idx.num_experts != num_experts {
            return bad(format!(
                "shape {}x{}, model {num_layers}x{num_experts}",
                idx.num_layers, idx.num_experts
            ));
        }
        if let Some(es) = expert_size.filter(|&es| es != idx.expert_size) {
            return bad(format!("expert size {}, layer files {es}", idx.expert_size));
        }
        if idx.slot_stride < idx.expert_size {
            return bad(format!("slot stride {} < expert size {}", idx.slot_stride, idx.expert_size));
        }
        let file = File::open(dir.join(DATA_FILE))?;
        let want = idx.slots.len() as u64 * idx.slot_stride as u64;
        let have = file.metadata()?.len();
        if have != want {
            return bad(format!("{DATA_FILE} is {have} bytes, index wants {want} (partial copy?)"));
        }
        if nocache {
            super::weight_file::set_nocache(&file)?;
        }
        let mut slot_of = vec![0u32; num_layers * num_experts];
        let mut per_layer = vec![0u32; num_layers];
        for (s, &[l, e]) in idx.slots.iter().enumerate() {
            let (l, e) = (l as usize, e as usize);
            if l >= num_layers || e >= num_experts {
                return bad(format!("slot {s} addresses layer {l} expert {e}"));
            }
            let at = &mut slot_of[l * num_experts + e];
            if *at != 0 {
                return bad(format!("layer {l} expert {e} listed twice"));
            }
            *at = s as u32 + 1;
            per_layer[l] += 1;
            // A layer the copy was built from must still be the same
            // file. A layer missing now is fine only when every one of
            // its experts is warm (checked by the caller).
            let built = idx.layer_bytes.get(l).copied().flatten();
            let now = primary_bytes.get(l).copied().flatten();
            if let (Some(b), Some(n)) = (built, now) {
                if b != n {
                    return bad(format!("layer {l} file is {n} bytes, the copy was made from {b}"));
                }
            }
        }
        Ok(Some(Self {
            file,
            slot_of,
            num_experts,
            slot_stride: idx.slot_stride as u64,
            expert_size: idx.expert_size,
            per_layer,
            slots: idx.slots.len(),
        }))
    }

    /// Byte offset of `(layer, expert)` in the data file, if warm.
    #[inline]
    pub fn offset(&self, layer: usize, expert: usize) -> Option<u64> {
        let s = *self.slot_of.get(layer * self.num_experts + expert)?;
        (s != 0).then(|| (s - 1) as u64 * self.slot_stride)
    }

    /// `true` iff every expert of `layer` is warm (the layer can be
    /// served without its primary file).
    pub fn covers_layer(&self, layer: usize) -> bool {
        self.per_layer.get(layer).is_some_and(|&n| n as usize == self.num_experts)
    }

    /// Bytes per expert blob.
    pub fn expert_size(&self) -> usize {
        self.expert_size
    }

    /// Warm experts in total.
    pub fn len(&self) -> usize {
        self.slots
    }

    /// `true` if no expert is warm.
    pub fn is_empty(&self) -> bool {
        self.slots == 0
    }

    /// Read `out.len()` bytes at `off` (a slot offset). Returns bytes
    /// read; loops over short reads.
    pub fn read_at(&self, out: &mut [u8], off: u64) -> io::Result<usize> {
        let mut done = 0;
        while done < out.len() {
            let n = self.file.read_at(&mut out[done..], off + done as u64)?;
            if n == 0 {
                break;
            }
            done += n;
        }
        Ok(done)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write_tier(dir: &Path, idx: &WarmIndex, data_len: u64) {
        let w = dir.join(WARM_DIR);
        std::fs::create_dir_all(&w).unwrap();
        std::fs::write(w.join(INDEX_FILE), serde_json::to_vec(idx).unwrap()).unwrap();
        File::create(w.join(DATA_FILE)).unwrap().set_len(data_len).unwrap();
    }

    fn index() -> WarmIndex {
        WarmIndex {
            version: INDEX_VERSION,
            num_layers: 2,
            num_experts: 4,
            expert_size: 100,
            slot_stride: 128,
            layer_bytes: vec![Some(400), Some(400)],
            slots: vec![[0, 3], [1, 0], [1, 1], [1, 2], [1, 3]],
        }
    }

    fn scratch(tag: &str) -> std::path::PathBuf {
        let d = std::env::temp_dir().join(format!("streammoe-warm-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        d
    }

    #[test]
    fn absent_dir_is_none() {
        let d = scratch("none");
        assert!(WarmTier::open(&d, 2, 4, Some(100), &[None, None], false).unwrap().is_none());
    }

    #[test]
    fn offsets_and_coverage() {
        let d = scratch("ok");
        write_tier(&d, &index(), 5 * 128);
        let t = WarmTier::open(&d, 2, 4, Some(100), &[Some(400), None], false).unwrap().unwrap();
        assert_eq!(t.len(), 5);
        assert_eq!(t.offset(0, 3), Some(0));
        assert_eq!(t.offset(1, 2), Some(3 * 128));
        assert_eq!(t.offset(0, 0), None);
        assert!(!t.covers_layer(0) && t.covers_layer(1));
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn mismatches_are_errors() {
        let d = scratch("bad");
        // Partial data file.
        write_tier(&d, &index(), 4 * 128);
        assert!(matches!(WarmTier::open(&d, 2, 4, Some(100), &[None, None], false), Err(WarmTierError::Mismatch(_))));
        write_tier(&d, &index(), 5 * 128);
        // Other expert size (e.g. a 4-bit copy against 3-bit files).
        assert!(WarmTier::open(&d, 2, 4, Some(90), &[None, None], false).is_err());
        // Layer file changed since the copy.
        assert!(WarmTier::open(&d, 2, 4, Some(100), &[Some(800), None], false).is_err());
        // Other model shape.
        assert!(WarmTier::open(&d, 3, 4, Some(100), &[None, None, None], false).is_err());
        // Duplicate slot.
        let mut dup = index();
        dup.slots[1] = [0, 3];
        write_tier(&d, &dup, 5 * 128);
        assert!(WarmTier::open(&d, 2, 4, Some(100), &[None, None], false).is_err());
        let _ = std::fs::remove_dir_all(&d);
    }
}
