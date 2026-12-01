//! The float casts, against their definition rather than their code.
//!
//! What `save_dtype` stores is the input rounded to the nearest value the
//! target can hold, ties to even, overflowing to infinity past the largest
//! finite value by half a step - IEEE 754's round-to-nearest. The oracle here
//! is that sentence, computed in f64 over a table of every value the target
//! holds; it shares no code with `cast.rs`. Where the input space is small
//! enough the test walks all of it, which makes it a proof rather than a
//! sample: every bf16, every fp16, every float8 of both formats.
//!
//! The bugs it stands for: a NaN cast to bf16 came out +Inf (0.0.6); float64,
//! float16 and bfloat16 sources skipped `save_dtype` (0.0.6); a typo in
//! `save_dtype` was silently "no cast" (0.0.6); an unknown dtype on load was
//! read as float32 (0.0.6).

use moonclip::cast::{
    bf16_to_fp32, cast_tensor, fp16_to_fp32, fp32_to_bf16, fp32_to_fp16, fp32_to_fp8, fp8_to_fp32,
    uncast_tensor, DType, E4M3FN, E5M2,
};
use proptest::prelude::*;

/// Every value a format holds, as (bits, value), positive finite only and in
/// ascending order, then one more: the value the next step up would have had,
/// which is where rounding to infinity starts.
struct Table {
    values: Vec<(u16, f64)>,
    inf_bits: u16,
    sign_bit: u16,
}

impl Table {
    /// fp16 from its definition: 5 exponent bits with bias 15, 10 mantissa
    /// bits, subnormals below exponent 1.
    fn fp16() -> &'static Self {
        static TABLE: std::sync::OnceLock<Table> = std::sync::OnceLock::new();
        TABLE.get_or_init(Self::build_fp16)
    }

    fn build_fp16() -> Self {
        let decode = |h: u16| {
            let (e, m) = ((h >> 10) & 0x1f, (h & 0x3ff) as f64);
            if e == 0 { m * 2f64.powi(-24) } else { (1024.0 + m) * 2f64.powi(e as i32 - 25) }
        };
        let mut values: Vec<(u16, f64)> = (0..0x7c00u16).map(|h| (h, decode(h))).collect();
        values.push((0x7c00, 65536.0));
        Table { values, inf_bits: 0x7c00, sign_bit: 0x8000 }
    }

    /// bf16 from its definition: the top half of an fp32.
    fn bf16() -> &'static Self {
        static TABLE: std::sync::OnceLock<Table> = std::sync::OnceLock::new();
        TABLE.get_or_init(Self::build_bf16)
    }

    fn build_bf16() -> Self {
        let mut values: Vec<(u16, f64)> =
            (0..0x7f80u16).map(|b| (b, f32::from_bits((b as u32) << 16) as f64)).collect();
        values.push((0x7f80, 2f64.powi(128)));
        Table { values, inf_bits: 0x7f80, sign_bit: 0x8000 }
    }

    /// The bits `x` rounds to: nearest, ties to the even pattern.
    fn round(&self, x: f32) -> u16 {
        let sign = if x.is_sign_negative() { self.sign_bit } else { 0 };
        let a = (x as f64).abs();
        if x.is_infinite() {
            return sign | self.inf_bits;
        }
        let i = self.values.partition_point(|(_, v)| *v <= a) - 1;
        let (lo_bits, lo) = self.values[i];
        let bits = match self.values.get(i + 1) {
            None => lo_bits,
            Some(&(hi_bits, hi)) => {
                let (dl, dh) = (a - lo, hi - a);
                if dl < dh || (dl == dh && lo_bits % 2 == 0) { lo_bits } else { hi_bits }
            }
        };
        sign | bits
    }
}

fn f32s(bytes: &[u8]) -> Vec<f32> {
    bytes.chunks(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()
}

fn bytes_of(xs: &[f32]) -> Vec<u8> {
    xs.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn u16s(bytes: &[u8]) -> Vec<u16> {
    bytes.chunks(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect()
}

fn is_bf16_nan(b: u16) -> bool { b & 0x7f80 == 0x7f80 && b & 0x7f != 0 }
fn is_fp16_nan(h: u16) -> bool { h & 0x7c00 == 0x7c00 && h & 0x3ff != 0 }

/// Every bf16 survives a trip through fp32 and back, bit for bit; every NaN
/// comes back a NaN.
#[test]
fn every_bf16_round_trips() {
    let all: Vec<u8> = (0..=u16::MAX).flat_map(|b| b.to_le_bytes()).collect();
    let back = u16s(&fp32_to_bf16(&bf16_to_fp32(&all).unwrap()).unwrap());
    for (b, got) in (0..=u16::MAX).zip(back) {
        if is_bf16_nan(b) {
            assert!(is_bf16_nan(got), "bf16 NaN {b:#06x} came back {got:#06x}");
        } else {
            assert_eq!(got, b, "bf16 {b:#06x} came back {got:#06x}");
        }
    }
}

/// Every fp16 widens to its exact value and narrows back to itself.
#[test]
fn every_fp16_round_trips_and_widens_exactly() {
    let table = Table::fp16();
    let all: Vec<u8> = (0..=u16::MAX).flat_map(|h| h.to_le_bytes()).collect();
    let wide = f32s(&fp16_to_fp32(&all).unwrap());
    let back = u16s(&fp32_to_fp16(&bytes_of(&wide)).unwrap());
    for (h, (w, got)) in (0..=u16::MAX).zip(wide.iter().zip(back)) {
        if is_fp16_nan(h) {
            assert!(w.is_nan(), "fp16 NaN {h:#06x} widened to {w}");
            assert!(is_fp16_nan(got), "fp16 NaN {h:#06x} came back {got:#06x}");
            continue;
        }
        let mag = h & 0x7fff;
        if mag < 0x7c00 {
            let exact = table.values[mag as usize].1;
            assert_eq!(w.abs() as f64, exact, "fp16 {h:#06x} widened to {w}, not {exact}");
        }
        assert_eq!(got, h, "fp16 {h:#06x} came back {got:#06x}");
    }
}

/// Every float8 of both formats survives a trip through fp32 at scale 1, and
/// a NaN stays a NaN.
#[test]
fn every_fp8_round_trips() {
    for fmt in [&E4M3FN, &E5M2] {
        let all: Vec<u8> = (0..=u8::MAX).collect();
        let wide = fp8_to_fp32(&all, fmt, 1.0).unwrap();
        let back = fp32_to_fp8(&wide, fmt, 1.0).unwrap();
        for ((b, w), got) in all.iter().zip(f32s(&wide)).zip(back) {
            if w.is_nan() {
                let again = f32s(&fp8_to_fp32(&[got], fmt, 1.0).unwrap())[0];
                assert!(again.is_nan(), "{} NaN {b:#04x} came back {got:#04x}", fmt.name);
            } else {
                assert_eq!(got, *b, "{} {b:#04x} ({w}) came back {got:#04x}", fmt.name);
            }
        }
    }
}

/// `x` stored as `target` and widened back, by the oracle.
fn round_trip(x: f32, target: &DType) -> f32 {
    match target {
        DType::BFloat16 => f32::from_bits((Table::bf16().round(x) as u32) << 16),
        _ => {
            let table = Table::fp16();
            let h = table.round(x);
            let v = if h & 0x7fff == 0x7c00 { f64::INFINITY } else { table.values[(h & 0x7fff) as usize].1 };
            (if h & 0x8000 != 0 { -v } else { v }) as f32
        }
    }
}

fn any_f32() -> impl Strategy<Value = f32> {
    // Bits, not values: every class equally - NaNs, infinities, subnormals.
    // And ties on purpose, which random bits almost never land on: exactly
    // half a bf16 step, half an fp16 step, and half the smallest fp16
    // subnormal and its neighbours.
    prop_oneof![
        3 => any::<u32>(),
        1 => any::<u32>().prop_map(|b| (b & !0xFFFF) | 0x8000),
        1 => any::<u32>().prop_map(|b| (b & !0x1FFF) | 0x1000),
        1 => (any::<bool>(), 100u32..114, any::<u32>()).prop_map(|(neg, e, m)| ((neg as u32) << 31) | (e << 23) | (m & 0x7FFFFF & !0x7FF)),
    ]
    .prop_map(f32::from_bits)
}

proptest! {
    #![proptest_config(ProptestConfig {
        cases: std::env::var("PROPTEST_CASES").ok().and_then(|v| v.parse().ok()).unwrap_or(2048),
        ..ProptestConfig::default()
    })]

    /// fp32 to bf16 is round-to-nearest-even, and a NaN stays a NaN: it was
    /// +Inf (0.0.6), which a training run resumed from reads as a number.
    #[test]
    fn fp32_to_bf16_rounds_to_nearest_even(xs in prop::collection::vec(any_f32(), 1..64)) {
        let got = u16s(&fp32_to_bf16(&bytes_of(&xs)).unwrap());
        let table = Table::bf16();
        for (x, b) in xs.iter().zip(got) {
            if x.is_nan() {
                prop_assert!(is_bf16_nan(b), "NaN {:#010x} became {:#06x}", x.to_bits(), b);
            } else {
                prop_assert_eq!(b, table.round(*x), "{} ({:#010x})", x, x.to_bits());
            }
        }
    }

    /// fp32 to fp16 the same, subnormals and overflow included.
    #[test]
    fn fp32_to_fp16_rounds_to_nearest_even(xs in prop::collection::vec(any_f32(), 1..64)) {
        let got = u16s(&fp32_to_fp16(&bytes_of(&xs)).unwrap());
        let table = Table::fp16();
        for (x, h) in xs.iter().zip(got) {
            if x.is_nan() {
                prop_assert!(is_fp16_nan(h), "NaN {:#010x} became {:#06x}", x.to_bits(), h);
            } else {
                prop_assert_eq!(h, table.round(*x), "{} ({:#010x})", x, x.to_bits());
            }
        }
    }

    /// What `save_dtype` stores and a load hands back: a float32 tensor comes
    /// back as float32, each element the rounded one; through float64 it comes
    /// back exactly.
    #[test]
    fn a_cast_tensor_loads_back_as_its_rounding(xs in prop::collection::vec(any_f32(), 1..64)) {
        let data = bytes_of(&xs);
        for target in [DType::BFloat16, DType::Float16, DType::Float64] {
            let (stored, name, scale) = cast_tensor(&data, "float32", &target).unwrap();
            let back = uncast_tensor(&stored, &name, "float32", scale).unwrap();
            prop_assert_eq!(back.len(), data.len(), "{:?} changes the length", target);
            let expect: Vec<f32> = if xs.iter().any(|x| x.is_nan()) && target != DType::Float64 {
                // Rounded one by one below, NaNs aside: the oracle has no NaN.
                xs.iter().map(|x| if x.is_nan() { f32::NAN } else { round_trip(*x, &target) }).collect()
            } else { match target {
                DType::BFloat16 => xs.iter().map(|x| f32::from_bits((Table::bf16().round(*x) as u32) << 16)).collect(),
                DType::Float16 => {
                    let table = Table::fp16();
                    xs.iter().map(|x| {
                        let h = table.round(*x);
                        let v = if h & 0x7fff == 0x7c00 { f64::INFINITY } else { table.values[(h & 0x7fff) as usize].1 };
                        (if h & 0x8000 != 0 { -v } else { v }) as f32
                    }).collect()
                }
                _ => xs.clone(),
            } };
            for (i, (got, want)) in f32s(&back).iter().zip(expect).enumerate() {
                prop_assert!(got.to_bits() == want.to_bits() || (got.is_nan() && xs[i].is_nan()),
                    "{:?}: element {} = {} came back {}, not {}", target, i, xs[i], got, want);
            }
        }
    }

    /// A float16, bfloat16 or float64 source is cast as well, not passed
    /// through (0.0.6): what is stored is the target dtype.
    #[test]
    fn every_float_source_is_cast(xs in prop::collection::vec(any_f32(), 1..16)) {
        let as_bf16 = fp32_to_bf16(&bytes_of(&xs)).unwrap();
        let as_f16 = fp32_to_fp16(&bytes_of(&xs)).unwrap();
        let as_f64: Vec<u8> = xs.iter().flat_map(|x| (*x as f64).to_le_bytes()).collect();
        for (src, bytes) in [("bfloat16", &as_bf16), ("float16", &as_f16), ("float64", &as_f64)] {
            for target in [DType::BFloat16, DType::Float16, DType::Float32] {
                let (stored, name, _) = cast_tensor(bytes, src, &target).unwrap();
                if src == target.to_str() { continue; }
                prop_assert_eq!(&name, target.to_str(), "{} to {:?} stored as {}", src, target, name);
                prop_assert_eq!(stored.len(), xs.len() * target.element_size());
            }
        }
    }

    /// Integers, bools and dtypes the crate does not know are stored and
    /// loaded as they came, whatever `save_dtype` says: an unknown dtype was
    /// read back as float32 (0.0.6).
    #[test]
    fn anything_not_a_float_is_left_alone(
        bytes in prop::collection::vec(any::<u8>(), 0..64),
        dtype in prop::sample::select(vec!["int64", "int32", "uint8", "bool", "complex64", "float4_e2m1", "qint8"]),
    ) {
        for target in [DType::BFloat16, DType::Float16, DType::Float64, DType::Float8E4M3] {
            let (stored, name, scale) = cast_tensor(&bytes, dtype, &target).unwrap();
            prop_assert_eq!(&stored, &bytes);
            prop_assert_eq!(name.as_str(), dtype);
            prop_assert_eq!(uncast_tensor(&stored, &name, dtype, scale).unwrap(), bytes.clone());
        }
        prop_assert_eq!(uncast_tensor(&bytes, dtype, "float32", None).unwrap(), bytes.clone());
    }

    /// A `save_dtype` that is not a dtype is refused, never read as "no cast"
    /// (0.0.6).
    #[test]
    fn a_save_dtype_typo_is_refused(s in "[a-z0-9_]{1,12}") {
        let known = ["bf16", "bfloat16", "fp16", "float16", "fp32", "float32", "fp64", "float64", "double",
                     "fp8", "float8", "fp8_e4m3", "float8_e4m3fn", "fp8_e5m2", "float8_e5m2", "none"];
        prop_assert_eq!(DType::parse(&s).is_ok(), known.contains(&s.as_str()), "{}", s);
    }
}

/// Every one of the 2^32 fp32 bit patterns, through both narrowings, against
/// the oracle: a proof by exhaustion that fp32 to bf16 and fp32 to fp16 are
/// round-to-nearest-even, NaN to NaN. Minutes in release, so ignored by
/// default: `cargo test --release --test cast_properties -- --ignored`.
#[test]
#[ignore]
fn every_fp32_narrows_to_nearest_even() {
    use rayon::prelude::*;
    let (bf16, fp16) = (Table::bf16(), Table::fp16());
    (0u32..1 << 12).into_par_iter().for_each(|hi| {
        let xs: Vec<f32> = (0u32..1 << 20).map(|lo| f32::from_bits(hi << 20 | lo)).collect();
        let data = bytes_of(&xs);
        let as_bf16 = u16s(&fp32_to_bf16(&data).unwrap());
        let as_fp16 = u16s(&fp32_to_fp16(&data).unwrap());
        for (i, x) in xs.iter().enumerate() {
            if x.is_nan() {
                assert!(is_bf16_nan(as_bf16[i]) && is_fp16_nan(as_fp16[i]), "NaN {:#010x}", x.to_bits());
            } else {
                assert_eq!(as_bf16[i], bf16.round(*x), "bf16 of {:#010x}", x.to_bits());
                assert_eq!(as_fp16[i], fp16.round(*x), "fp16 of {:#010x}", x.to_bits());
            }
        }
    });
}
