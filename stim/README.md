# stim

Safe Rust bindings for [Stim 1.16.0](https://github.com/quantumlib/Stim/tree/v1.16.0).
Building requires Rust 1.88+ and a C++20 compiler. The companion
[`stim-cxx`](https://crates.io/crates/stim-cxx) crate bundles Stim's C++ source.

```rust
fn main() -> stim::Result<()> {
    let circuit: stim::Circuit = "X 0\nM 0 1".parse()?;
    let mut sampler = circuit.try_compile_sampler(false, 42)?;
    assert_eq!(sampler.try_sample_bit_packed(3)?, [1, 1, 1]);
    Ok(())
}
```

Reuse a compiled sampler across batches. Use `sample` for a boolean
`ndarray`, or `try_sample_bit_packed` for a byte-aligned row per shot,
least significant bit first. The checked methods return `stim::Result<T>`.

Rust also provides `stim::noise::UniformDepolarizing` and `stim::noise::Si1000`.
Apply either preset or a custom `stim::noise::NoiseModel` with
`stim::Circuit::with_noise`.

See the [Rust documentation](https://docs.rs/stim/) and the
[Python-to-Rust API map](https://github.com/inmzhang/stim-rs/blob/main/docs/api.md).
