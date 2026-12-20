//! One adapter's contribution to one dense projection: built at load time, consumed by baking, the GPU upload and
//! the CPU run-time deltas. Discovery is backend-independent; `finalize` assigns Runtime vs Baked once the backend
//! is known (`gpu_lora`), or when the fast CPU path applies deltas at run time for everything.

use crate::model::{DenseProj, Lora};
use crate::weights::Weights;
use std::borrow::Cow;

/// What happens to one adapter/target pair: added at run time, baked into an F32 base copy, excluded (multiplier
/// zero), or rejected (invalid; reported, never applied).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Disposition { Runtime, Baked, Scale0, Rejected }

/// One adapter's factors for one exact projection. Factors stay owned by `Model::loras`; the record references them
/// by adapter index and source tensor name, so a shared A (fused split) is stored and uploaded once.
pub struct LoraPlanEntry {
    /// Index into `Model::loras`.
    pub adapter: usize,
    /// The adapter's tensor name; the fused parent's name for split records.
    pub source: String,
    /// Layer index of the target, from the tensor name.
    pub layer: Option<usize>,
    /// GPU projection hook; `None` marks a bake-only fallback (fused parent whose halves are missing).
    pub proj: Option<DenseProj>,
    pub in_dim: usize,
    /// Rows of this record's B (the half's rows for fused splits).
    pub out_dim: usize,
    pub mult: f32,
    /// Source rank (the adapter's rank): the multiplier and the unique-factor accounting use it.
    pub rank: usize,
    /// Effective execution rank: the rank the GPU kernels run at. Equal to `rank` unless a fused half's B has a
    /// proper contiguous subset of active columns, in which case the half runs at that subset's width.
    pub eff_rank: usize,
    /// Row offset into the shared A (and column offset into the parent B) of this record's compacted selection.
    /// Zero when the record is not compacted (`eff_rank == rank`).
    pub a_off: usize,
    /// Element offset into the entry's B (`row_offset * rank` for fused halves).
    pub b_off: usize,
    /// Address of the base tensor at build time (the CPU delta key); `None` when the target is missing.
    pub base_ptr: Option<usize>,
    /// True when the byte rule routes this pair to the runtime branch.
    pub eligible: bool,
    pub disp: Disposition,
    pub reason: Option<String>,
}

impl LoraPlanEntry {
    /// The factors this record reads: A in full (shared), B over this record's row range.
    pub fn factors<'e>(&self, loras: &'e [Lora]) -> Option<(&'e [f32], &'e [f32])> {
        let e = loras.get(self.adapter)?.entries.get(self.source.as_str())?;
        let a = e.a.first()?.as_slice();
        let b = e.b.first()?.as_slice();
        let end = self.b_off.checked_add(self.out_dim.checked_mul(self.rank)?)?;
        b.get(self.b_off..end).map(|bs| (a, bs))
    }

    /// The same factors, but an invalid B range is a load failure with a descriptive error, never a target silently
    /// skipped: a Runtime record whose slice does not fit means the plan and the adapter disagree.
    pub fn factors_checked<'e>(&self, loras: &'e [Lora]) -> anyhow::Result<(&'e [f32], &'e [f32])> {
        let Some(e) = loras.get(self.adapter).and_then(|l| l.entries.get(self.source.as_str())) else {
            anyhow::bail!("lora: {} (adapter {}) has no factor entry", self.source, self.adapter);
        };
        let Some(a) = e.a.first() else { anyhow::bail!("lora: {} has no A factor", self.source) };
        let Some(b) = e.b.first() else { anyhow::bail!("lora: {} has no B factor", self.source) };
        let end = self.b_off.checked_add(self.out_dim.checked_mul(self.rank).unwrap_or(usize::MAX)).unwrap_or(usize::MAX);
        anyhow::ensure!(end <= b.len(),
            "lora: {} rank {} B rows [{}..{}) do not fit the {}-element B factor",
            self.source, self.rank, self.b_off, end, b.len());
        Ok((a.as_slice(), &b[self.b_off..end]))
    }

    /// The factors the GPU upload runs: the shared full A (offset-view cached by adapter and source) and the B to
    /// upload, packed to this record's active columns when it is compacted (`eff_rank < rank`), else the full slice.
    /// A lossless transform: `mult * B_packed @ (A[a_off..a_off + eff_rank] @ x)` equals the full-rank delta.
    pub fn factors_gpu<'e>(&self, loras: &'e [Lora]) -> anyhow::Result<(&'e [f32], Cow<'e, [f32]>)> {
        let (a, b) = self.factors_checked(loras)?;
        if self.eff_rank == self.rank { return Ok((a, Cow::Borrowed(b))); }
        let (a_off, end) = (self.a_off, self.a_off + self.eff_rank);
        anyhow::ensure!(end <= self.rank, "lora: {} compacted rank [{}..{}) exceeds the source rank {}", self.source, a_off, end, self.rank);
        // end <= rank and the A is rank * in_dim (dims_ok at build), so end * in_dim <= A.len(): no overflow.
        let a_start = end * self.in_dim;
        anyhow::ensure!(a_start <= a.len(), "lora: {} compacted A rows [{}..{}) do not fit the {}-element A", self.source, a_off, end, a.len());
        let mut packed = vec![0.0f32; self.out_dim.checked_mul(self.eff_rank).unwrap_or(0)];
        for o in 0..self.out_dim {
            packed[o * self.eff_rank..o * self.eff_rank + self.eff_rank]
                .copy_from_slice(&b[o * self.rank + a_off..o * self.rank + end]);
        }
        Ok((a, Cow::Owned(packed)))
    }
}

fn mult_of(lora: &Lora, rank: usize) -> f32 {
    if lora.alpha > 0.0 { lora.scale * lora.alpha / rank as f32 } else { lora.scale }
}

fn layer_of(name: &str) -> Option<usize> {
    name.strip_prefix("blk.").and_then(|r| r.split('.').next()).and_then(|i| i.parse().ok())
}

fn proj_of(name: &str) -> Option<DenseProj> {
    for (suffix, proj) in [
        (".attn_q.weight", DenseProj::Q),
        (".attn_k.weight", DenseProj::K),
        (".attn_v.weight", DenseProj::V),
        (".attn_output.weight", DenseProj::O),
        (".ffn_gate_shexp.weight", DenseProj::Gate),
        (".ffn_up_shexp.weight", DenseProj::Up),
        (".ffn_down_shexp.weight", DenseProj::Down),
        (".ffn_gate.weight", DenseProj::Gate),
        (".ffn_up.weight", DenseProj::Up),
        (".ffn_down.weight", DenseProj::Down),
        (".attn_qkv.weight", DenseProj::Qkv),
        (".attn_gate.weight", DenseProj::DeltaGate),
        (".ssm_out.weight", DenseProj::Ssm),
        (".ssm_beta.weight", DenseProj::SsmBeta),
        (".ssm_alpha.weight", DenseProj::SsmAlpha),
    ] {
        if name.ends_with(suffix) { return Some(proj); }
    }
    None
}

/// The byte rule: the runtime factors (F32) must be at least 2x more compact than the dense F32 matrix, in VRAM
/// and in decode reads.
fn eligible(in_dim: usize, out_dim: usize, rank: usize) -> bool {
    4 * rank * (in_dim + out_dim) * 2 < 4 * in_dim * out_dim
}

/// The contiguous active column range of one fused half's B rows: (start, end_exclusive), the tightest range
/// containing every non-zero element. None when the half has no active columns. A half whose B is fully populated
/// or all-zero is not compacted: the caller falls back to the full rank.
fn compact_range(b: &[f32], row_start: usize, rows: usize, rank: usize) -> Option<(usize, usize)> {
    let mut start = rank;
    let mut end = 0usize;
    for r in row_start..row_start + rows {
        for (c, &v) in b[r * rank..(r + 1) * rank].iter().enumerate() {
            if v != 0.0 { start = start.min(c); end = end.max(c + 1); }
        }
    }
    (start < end).then_some((start, end))
}

/// Backend-independent discovery: one record per adapter/target pair (two for a fused split whose halves exist),
/// with dimensions, split offsets, the byte rule and the base tensor address. Disposition stays `Baked` until
/// `finalize`.
pub fn build(w: &Weights<'_>, loras: &[Lora]) -> Vec<LoraPlanEntry> {
    let mut plan = Vec::new();
    for (ai, lora) in loras.iter().enumerate() {
        for (name, e) in &lora.entries {
            // Routed-expert path: the factors index activations and the residual row by their own dimensions.
            if name.ends_with("ffn_down_exps.weight") { continue; }
            let mult = mult_of(lora, e.rank);
            let dims_ok = e.rank > 0 && e.in_dim > 0 && e.out_dim > 0
                && e.a.first().is_none_or(|a| a.len() == e.rank * e.in_dim)
                && e.b.first().is_none_or(|b| b.len() == e.out_dim * e.rank);
            if !dims_ok {
                plan.push(LoraPlanEntry {
                    adapter: ai, source: name.clone(), layer: layer_of(name), proj: None,
                    in_dim: e.in_dim, out_dim: e.out_dim, mult, rank: e.rank, eff_rank: e.rank, a_off: 0, b_off: 0, base_ptr: None,
                    eligible: false, disp: Disposition::Rejected,
                    reason: Some(format!("factor dims {}x{} rank {} do not match the tensors", e.in_dim, e.out_dim, e.rank)),
                });
                continue;
            }
            if mult == 0.0 {
                plan.push(LoraPlanEntry {
                    adapter: ai, source: name.clone(), layer: layer_of(name), proj: None,
                    in_dim: e.in_dim, out_dim: e.out_dim, mult, rank: e.rank, eff_rank: e.rank, a_off: 0, b_off: 0, base_ptr: None,
                    eligible: false, disp: Disposition::Scale0, reason: None,
                });
                continue;
            }
            if e.n_expert != 1 {
                plan.push(LoraPlanEntry {
                    adapter: ai, source: name.clone(), layer: layer_of(name), proj: None,
                    in_dim: e.in_dim, out_dim: e.out_dim, mult, rank: e.rank, eff_rank: e.rank, a_off: 0, b_off: 0, base_ptr: None,
                    eligible: false, disp: Disposition::Rejected,
                    reason: Some(format!("{} experts, expected 1", e.n_expert)),
                });
                continue;
            }
            let elig = eligible(e.in_dim, e.out_dim, e.rank);
            // Fused parents: share A, split B by rows. The halves must exist and cover the parent's rows.
            if let Some(prefix) = name.strip_suffix(".attn_qkv_gate.weight") {
                let (qkv, gate) = (w.get(&format!("{prefix}.attn_qkv.weight")).ok(), w.get(&format!("{prefix}.attn_gate.weight")).ok());
                if let (Some(qkv), Some(gate)) = (qkv, gate)
                    && qkv.cols == e.in_dim && gate.cols == e.in_dim && qkv.rows + gate.rows == e.out_dim
                {
                    let b = e.b.first().map(|v| v.as_slice()).unwrap_or(&[]);
                    for (proj, base, rows, b_off) in [
                        (DenseProj::Qkv, &qkv, qkv.rows, 0),
                        (DenseProj::DeltaGate, &gate, gate.rows, qkv.rows * e.rank),
                    ] {
                        // A fused half runs at the contiguous width of its own active B columns: the A rows and B
                        // columns it needs form a tight subset, so the shared A is read through an offset view and
                        // the B is packed to that subset. Fully populated or all-zero halves keep the full rank.
                        let (eff_rank, a_off) = match compact_range(b, b_off / e.rank, rows, e.rank) {
                            Some((s, end)) if end - s < e.rank => (end - s, s),
                            _ => (e.rank, 0),
                        };
                        plan.push(LoraPlanEntry {
                            adapter: ai, source: name.clone(), layer: layer_of(name), proj: Some(proj),
                            in_dim: e.in_dim, out_dim: rows, mult, rank: e.rank, eff_rank, a_off, b_off,
                            base_ptr: Some(base.data.as_ptr() as usize), eligible: elig,
                            disp: Disposition::Baked, reason: None,
                        });
                    }
                    continue;
                }
            }
            if let Some(prefix) = name.strip_suffix(".ssm_beta_alpha.weight") {
                let (beta, alpha) = (w.get(&format!("{prefix}.ssm_beta.weight")).ok(), w.get(&format!("{prefix}.ssm_alpha.weight")).ok());
                if let (Some(beta), Some(alpha)) = (beta, alpha)
                    && beta.cols == e.in_dim && alpha.cols == e.in_dim && beta.rows + alpha.rows == e.out_dim
                {
                    let b = e.b.first().map(|v| v.as_slice()).unwrap_or(&[]);
                    for (proj, base, rows, b_off) in [
                        (DenseProj::SsmBeta, &beta, beta.rows, 0),
                        (DenseProj::SsmAlpha, &alpha, alpha.rows, beta.rows * e.rank),
                    ] {
                        let (eff_rank, a_off) = match compact_range(b, b_off / e.rank, rows, e.rank) {
                            Some((s, end)) if end - s < e.rank => (end - s, s),
                            _ => (e.rank, 0),
                        };
                        plan.push(LoraPlanEntry {
                            adapter: ai, source: name.clone(), layer: layer_of(name), proj: Some(proj),
                            in_dim: e.in_dim, out_dim: rows, mult, rank: e.rank, eff_rank, a_off, b_off,
                            base_ptr: Some(base.data.as_ptr() as usize), eligible: elig,
                            disp: Disposition::Baked, reason: None,
                        });
                    }
                    continue;
                }
            }
            // Regular target: validate against the base tensor; an unknown or mismatched name bakes nothing.
            let base = w.get(name).ok();
            let (base_ptr, proj) = match &base {
                Some(b) if b.cols == e.in_dim && b.rows == e.out_dim => (Some(b.data.as_ptr() as usize), proj_of(name)),
                Some(b) => {
                    plan.push(LoraPlanEntry {
                        adapter: ai, source: name.clone(), layer: layer_of(name), proj: None,
                        in_dim: e.in_dim, out_dim: e.out_dim, mult, rank: e.rank, eff_rank: e.rank, a_off: 0, b_off: 0,
                        base_ptr: None, eligible: elig, disp: Disposition::Rejected,
                        reason: Some(format!("target is {}x{}, adapter is {}x{}", b.rows, b.cols, e.out_dim, e.in_dim)),
                    });
                    continue;
                }
                None => {
                    plan.push(LoraPlanEntry {
                        adapter: ai, source: name.clone(), layer: layer_of(name), proj: None,
                        in_dim: e.in_dim, out_dim: e.out_dim, mult, rank: e.rank, eff_rank: e.rank, a_off: 0, b_off: 0,
                        base_ptr: None, eligible: elig, disp: Disposition::Rejected,
                        reason: Some("target not found".into()),
                    });
                    continue;
                }
            };
            plan.push(LoraPlanEntry {
                adapter: ai, source: name.clone(), layer: layer_of(name), proj,
                in_dim: e.in_dim, out_dim: e.out_dim, mult, rank: e.rank, eff_rank: e.rank, a_off: 0, b_off: 0,
                base_ptr, eligible: elig, disp: Disposition::Baked, reason: None,
            });
        }
    }
    plan
}

/// Assign Runtime vs Baked. `cpu_runtime` (the fast CPU path) applies deltas at run time for everything it found;
/// otherwise a record runs only when the GPU has dense LoRA kernels and the record has a projection hook.
pub fn finalize(plan: &mut [LoraPlanEntry], gpu_lora: bool, cpu_runtime: bool) {
    for rec in plan.iter_mut() {
        if matches!(rec.disp, Disposition::Scale0 | Disposition::Rejected) { continue; }
        rec.disp = if cpu_runtime || (gpu_lora && rec.eligible && rec.proj.is_some()) {
            Disposition::Runtime
        } else {
            Disposition::Baked
        };
    }
}

/// Unique factor bytes of the Runtime records, split into A (counted once per adapter and source, the fused halves
/// share it) and B (each record's packed width: the compacted active columns for a fused half, the full rank otherwise).
pub fn runtime_factor_bytes(plan: &[LoraPlanEntry], loras: &[Lora]) -> (usize, usize) {
    let mut a_bytes = 0usize;
    let mut b_bytes = 0usize;
    let mut seen: std::collections::HashSet<(usize, &str)> = std::collections::HashSet::new();
    for rec in plan.iter().filter(|r| r.disp == Disposition::Runtime) {
        let Some((a, _)) = rec.factors(loras) else { continue };
        if seen.insert((rec.adapter, rec.source.as_str())) { a_bytes += a.len() * 4; }
        b_bytes += rec.out_dim * rec.eff_rank * 4;
    }
    (a_bytes, b_bytes)
}

pub fn runtime_bytes(plan: &[LoraPlanEntry], loras: &[Lora]) -> usize {
    let (a_bytes, b_bytes) = runtime_factor_bytes(plan, loras);
    a_bytes + b_bytes
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::LoraEntry;

    /// A fused parent whose B halves carry distinguishable values: each half's factors must be exactly the parent's
    /// row range, and each half's delta must equal the explicit `mult * B[rows] @ (A @ x)` reference. An out-of-range
    /// record is a descriptive error, never a silent skip.
    #[test]
    fn fused_halves_slice_their_own_rows() {
        let (in_dim, rank, qkv_rows, gate_rows) = (8, 4, 8, 4);
        let out_dim = qkv_rows + gate_rows;
        let mut seed = 0x1234_5678_dead_beefu64;
        let mut rnd = move || { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; (seed >> 40) as f32 / (1u64 << 23) as f32 - 1.0 };
        let a: Vec<f32> = (0..rank * in_dim).map(|_| rnd()).collect();
        let b: Vec<f32> = (0..out_dim * rank).map(|_| rnd()).collect();
        let loras = [Lora {
            scale: 1.0,
            alpha: 0.0,
            entries: [(
                "blk.0.attn_qkv_gate.weight".to_string(),
                LoraEntry { rank, in_dim, out_dim, n_expert: 1, a: vec![a.clone()], b: vec![b.clone()] },
            )].into_iter().collect(),
        }];
        let rec = |proj: DenseProj, rows: usize, b_off: usize| LoraPlanEntry {
            adapter: 0, source: "blk.0.attn_qkv_gate.weight".into(), layer: Some(0), proj: Some(proj),
            in_dim, out_dim: rows, mult: 1.0, rank, eff_rank: rank, a_off: 0, b_off, base_ptr: None, eligible: true,
            disp: Disposition::Runtime, reason: None,
        };
        let x: Vec<f32> = (0..in_dim).map(|i| i as f32 * 0.25 + 0.1).collect();
        let h: Vec<f32> = (0..rank).map(|r| a[r * in_dim..(r + 1) * in_dim].iter().zip(&x).map(|(p, q)| p * q).sum()).collect();
        for (proj, rows, b_off) in [(DenseProj::Q, qkv_rows, 0), (DenseProj::Gate, gate_rows, qkv_rows * rank)] {
            let (fa, fb) = rec(proj, rows, b_off).factors_checked(&loras).unwrap();
            // The shared A in full, and B over exactly this record's rows.
            assert_eq!(fa, &a[..], "the fused halves share the whole A");
            assert_eq!(fb, &b[b_off..b_off + rows * rank], "B over the record's rows only");
            // The half's delta equals the explicit reference over the parent's row range: B[rows] @ (A @ x).
            let base_row = b_off / rank;
            for o in 0..rows {
                let got: f32 = (0..rank).map(|r| fb[o * rank + r] * h[r]).sum();
                let want: f32 = (0..rank).map(|r| b[(base_row + o) * rank + r] * h[r]).sum();
                assert!((got - want).abs() < 1e-6, "{proj:?} half row {o}: {got} vs {want}");
            }
        }
        // A record whose B range does not fit errors with the offsets in the message.
        let bad = rec(DenseProj::Gate, gate_rows, (out_dim - 1) * rank);
        let err = bad.factors_checked(&loras).unwrap_err().to_string();
        assert!(err.contains("attn_qkv_gate") && err.contains("rank 4"), "descriptive error, got: {err}");
    }

    /// A fused source whose halves use disjoint contiguous column subsets (the Pi-Agent v5 pattern: Qkv on A rows
    /// 0..h, gate on A rows h..rank) compacts losslessly: each half's `factors_gpu` returns the offset A view and
    /// the packed B, and its delta equals the full-rank delta. Fully populated or all-zero halves are not compacted.
    #[test]
    fn fused_compaction_is_lossless() {
        let (in_dim, rank, qkv_rows, gate_rows) = (8, 8, 8, 8);
        let out_dim = qkv_rows + gate_rows;
        let half = rank / 2;
        // Qkv's B occupies columns 0..half, gate's columns half..rank; the other half of every row is zero.
        let a: Vec<f32> = (0..rank * in_dim).map(|i| (i as f32) * 0.1 - 0.4).collect();
        let mut b = vec![0.0f32; out_dim * rank];
        for r in 0..out_dim {
            let cols = if r < qkv_rows { 0..half } else { half..rank };
            for c in cols {
                b[r * rank + c] = ((r * rank + c) as f32) * 0.05 + 0.2;
            }
        }
        let loras = [Lora {
            scale: 1.0, alpha: 0.0,
            entries: [(
                "blk.0.attn_qkv_gate.weight".to_string(),
                LoraEntry { rank, in_dim, out_dim, n_expert: 1, a: vec![a.clone()], b: vec![b.clone()] },
            )].into_iter().collect(),
        }];
        // build()'s compaction detection: each half's active range is a proper contiguous subset.
        let (qkv_eff, qkv_off) = match compact_range(&b, 0, qkv_rows, rank) {
            Some((s, e)) => (e - s, s), None => (rank, 0),
        };
        let (gate_eff, gate_off) = match compact_range(&b, qkv_rows, gate_rows, rank) {
            Some((s, e)) => (e - s, s), None => (rank, 0),
        };
        assert_eq!((qkv_eff, qkv_off), (half, 0), "Qkv compacts to columns 0..{half}");
        assert_eq!((gate_eff, gate_off), (half, half), "gate compacts to columns {half}..{rank}");
        let rec = |proj: DenseProj, rows: usize, b_off: usize, eff_rank: usize, a_off: usize| LoraPlanEntry {
            adapter: 0, source: "blk.0.attn_qkv_gate.weight".into(), layer: Some(0), proj: Some(proj),
            in_dim, out_dim: rows, mult: 1.0, rank, eff_rank, a_off, b_off, base_ptr: None, eligible: true,
            disp: Disposition::Runtime, reason: None,
        };
        let x: Vec<f32> = (0..in_dim).map(|i| i as f32 * 0.25 + 0.1).collect();
        // The full-rank delta reference: h = A @ x over all rank rows, then B @ h over the half's rows.
        let h_full: Vec<f32> = (0..rank).map(|r| a[r * in_dim..(r + 1) * in_dim].iter().zip(&x).map(|(p, q)| p * q).sum()).collect();
        for (proj, rows, b_off, eff_rank, a_off) in [
            (DenseProj::Qkv, qkv_rows, 0, qkv_eff, qkv_off),
            (DenseProj::DeltaGate, gate_rows, qkv_rows * rank, gate_eff, gate_off),
        ] {
            let r = rec(proj, rows, b_off, eff_rank, a_off);
            let (a_gpu, b_gpu) = r.factors_gpu(&loras).unwrap();
            // The GPU A is the shared full A: the upload caches one full A per (adapter, source) so both fused halves
            // read the same buffer; the row offset is applied at kernel-launch time in apply_lora_dense, not here.
            assert_eq!(a_gpu, &a[..], "{proj:?}: GPU A is the shared full A");
            // The offset view the kernel reads: rows a_off..a_off + eff_rank of the full A.
            let a_view: Vec<f32> = a[a_off * in_dim..a_off * in_dim + eff_rank * in_dim].to_vec();
            // The GPU B is packed: out_dim rows of eff_rank active columns, taken from the parent's columns a_off..end.
            let b_packed: Vec<f32> = (0..rows)
                .flat_map(|o| b[(b_off / rank + o) * rank + a_off..(b_off / rank + o) * rank + a_off + eff_rank].to_vec())
                .collect();
            assert_eq!(b_gpu.as_ref(), &b_packed[..], "{proj:?}: GPU B is the packed active columns");
            // The compacted delta equals the full-rank delta over the half's rows.
            let h_gpu: Vec<f32> = (0..eff_rank).map(|r2| a_view[r2 * in_dim..(r2 + 1) * in_dim].iter().zip(&x).map(|(p, q)| p * q).sum()).collect();
            let base_row = b_off / rank;
            for o in 0..rows {
                let got: f32 = (0..eff_rank).map(|r2| b_gpu.as_ref()[o * eff_rank + r2] * h_gpu[r2]).sum();
                let want: f32 = (0..rank).map(|r2| b[(base_row + o) * rank + r2] * h_full[r2]).sum();
                assert!((got - want).abs() < 1e-5, "{proj:?} half row {o}: compacted {got} vs full {want}");
            }
        }
        // A fully populated half (every column active) is not compacted: eff_rank == rank, a_off == 0.
        let b_full = vec![0.5f32; out_dim * rank];
        assert_eq!(compact_range(&b_full, 0, qkv_rows, rank), Some((0, rank)), "full B has no proper subset");
        // An all-zero half is not compacted either.
        assert_eq!(compact_range(&vec![0.0f32; out_dim * rank], 0, qkv_rows, rank), None, "zero B has no active range");
    }
}
