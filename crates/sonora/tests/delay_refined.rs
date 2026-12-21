//! `AudioProcessingStats::delay_refined`: whether the AEC's delay comes from a
//! refined estimate.

#![cfg(feature = "aec3")]

use sonora::config::EchoCanceller;
use sonora::{AudioProcessing, Config, StreamConfig};

const RATE: usize = 48_000;
const FRAME: usize = RATE / 100;

/// Deterministic white noise in [-0.5, 0.5] (xorshift).
fn noise(len: usize, seed: u64) -> Vec<f32> {
    let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..len)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            ((state >> 40) as f32 / (1u64 << 24) as f32) - 0.5
        })
        .collect()
}

/// The AEC's delay comes from a coarse estimate first, and from a refined one
/// once its delay estimator converged, from which on it stays refined.
///
/// The far end is white noise, and the microphone holds its echo 40 ms later.
/// Over 2 s, the delay goes from coarse to refined at 36 ms, as AEC3 aligns
/// the reference its headroom of 2 ms ahead of the echo, in whole 4 ms
/// blocks: 4 ms times floor((40 ms - 2 ms) / 4 ms).
#[test]
fn delay_refined_once_estimate_converges() {
    let delay_samples = 40 * RATE / 1000;
    let len = 2 * RATE;
    let far = noise(len, 1);
    let mut apm = AudioProcessing::builder()
        .config(Config {
            echo_canceller: Some(EchoCanceller::default()),
            ..Config::default()
        })
        .capture_config(StreamConfig::new(RATE as u32, 1))
        .render_config(StreamConfig::new(RATE as u32, 1))
        .build();
    assert_eq!(apm.statistics().delay_refined, None);

    let mut unused = [0.0f32; FRAME];
    let mut out = [0.0f32; FRAME];
    // Each change of the delay and of whether it is refined.
    let mut delays: Vec<(i32, bool)> = Vec::new();
    for f in 0..len / FRAME {
        let range = f * FRAME..(f + 1) * FRAME;
        let mic: Vec<f32> = range
            .clone()
            .map(|n| n.checked_sub(delay_samples).map_or(0.0, |m| 0.5 * far[m]))
            .collect();
        apm.process_render_f32(&[&far[range]], &mut [&mut unused])
            .unwrap();
        apm.process_capture_f32(&[&mic], &mut [&mut out]).unwrap();
        let stats = apm.statistics();
        let delay = (
            stats.delay_ms.unwrap(),
            stats
                .delay_refined
                .expect("the AEC reports it with its delay"),
        );
        if delays.last() != Some(&delay) {
            delays.push(delay);
        }
    }

    assert!(!delays[0].1, "the first delay is refined: {delays:?}");
    let coarse = delays.iter().position(|&delay| delay == (36, false));
    let refined = delays.iter().position(|&delay| delay == (36, true));
    assert!(
        coarse.is_some() && refined > coarse,
        "no coarse delay of 36 ms before the refined one: {delays:?}"
    );
    assert_eq!(
        delays.last(),
        Some(&(36, true)),
        "the delay did not end refined at 36 ms: {delays:?}"
    );
    let refined = refined.unwrap();
    assert!(
        delays[refined..].iter().all(|&(_, refined)| refined),
        "the delay went back to coarse: {delays:?}"
    );
}
