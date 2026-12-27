use std::hint::black_box;
use std::io::Write;
use std::time::{Duration, Instant};

use stim::{Circuit, Gate, PauliString, Tableau, TableauSimulator, noise::UniformDepolarizing};

const CASES: &[&str] = &[
    "parse",
    "append",
    "get-cold",
    "get",
    "noise",
    "pauli",
    "tableau-export",
    "tableau-array",
    "tableau-import",
    "simulator-gates",
    "measure-packed",
    "measure-array",
    "detect-packed",
    "detect-array",
    "convert-packed",
    "convert-array",
    "dem-packed",
];

fn measure<T>(duration: Duration, mut operation: impl FnMut() -> T) -> (u64, u128) {
    let warmup = Instant::now();
    while warmup.elapsed() < Duration::from_millis(25) {
        black_box(operation());
    }
    let start = Instant::now();
    let mut iterations = 0;
    let mut batch = 1;
    loop {
        for _ in 0..batch {
            black_box(operation());
        }
        iterations += batch;
        let elapsed = start.elapsed();
        if elapsed >= duration {
            return (iterations, elapsed.as_nanos());
        }
        if elapsed < Duration::from_millis(1) && batch < 1024 {
            batch *= 2;
        }
    }
}

const SHOTS: u64 = 8192;

fn workload() -> Circuit {
    Circuit::generated_with_noise(
        "surface_code:rotated_memory_z",
        7,
        7,
        0.001,
        0.001,
        0.001,
        0.001,
    )
    .unwrap()
}

fn run(case: &str, duration: Duration) -> (u64, u128) {
    let circuit = workload();
    match case {
        "parse" => {
            let text = circuit.to_string();
            measure(duration, || text.parse::<Circuit>().unwrap())
        }
        "append" => measure(duration, || {
            let mut result = Circuit::new();
            for q in 0..512 {
                result.append(Gate::H, &[q], &[]).unwrap();
                result.append(Gate::CX, &[q, q + 1], &[]).unwrap();
            }
            result
        }),
        "get-cold" => {
            let flat = circuit.flattened();
            measure(duration, || flat.clone().get(-1).unwrap())
        }
        "get" => {
            let flat = circuit.flattened();
            measure(duration, || flat.get(black_box(-1)).unwrap())
        }
        "noise" => {
            let clean = circuit.without_noise();
            let noise = UniformDepolarizing::new(0.001).unwrap();
            measure(duration, || clean.with_noise(noise.clone()).unwrap())
        }
        "pauli" => {
            let p: PauliString = "XYZ_".repeat(4096).parse().unwrap();
            measure(duration, || p.to_ndarray_bit_packed())
        }
        "tableau-export" | "tableau-array" | "tableau-import" => {
            let n = 257;
            let mut source = Tableau::new(n);
            source
                .append(&Tableau::from_named_gate("CX").unwrap(), &[n - 1, 0])
                .unwrap();
            source
                .append(&Tableau::from_named_gate("Y").unwrap(), &[n - 1])
                .unwrap();
            if case == "tableau-export" {
                return measure(duration, || source.to_ndarray_bit_packed().unwrap());
            }
            if case == "tableau-array" {
                return measure(duration, || source.to_ndarray().unwrap());
            }
            let (xx, xz, zx, zz, xs, zs) = source.to_ndarray_bit_packed().unwrap();
            let recover = || {
                Tableau::from_ndarray_bit_packed(
                    xx.view(),
                    xz.view(),
                    zx.view(),
                    zz.view(),
                    xs.view(),
                    zs.view(),
                    n,
                )
                .unwrap()
            };
            assert_eq!(recover(), source);
            measure(duration, recover)
        }
        "simulator-gates" => {
            let mut sim = TableauSimulator::with_seed(42);
            let targets: Vec<_> = (0..128).collect();
            measure(duration, || {
                sim.h(&targets).unwrap();
                sim.cx(&targets).unwrap();
            })
        }
        "measure-packed" => {
            let mut sampler = circuit.compile_sampler_with_seed(false, 42);
            measure(duration, || sampler.sample_bit_packed(SHOTS))
        }
        "measure-array" => {
            let mut sampler = circuit.compile_sampler_with_seed(false, 42);
            measure(duration, || sampler.sample(SHOTS))
        }
        "detect-packed" => {
            let mut sampler = circuit.compile_detector_sampler_with_seed(42);
            measure(duration, || sampler.sample_bit_packed(SHOTS))
        }
        "detect-array" => {
            let mut sampler = circuit.compile_detector_sampler_with_seed(42);
            measure(duration, || sampler.sample_separate_observables(SHOTS))
        }
        "convert-packed" => {
            let input = circuit
                .compile_sampler_with_seed(false, 42)
                .sample_bit_packed(SHOTS);
            // The same harness also runs against 0.4, whose converter requires &mut self.
            let converter = &mut circuit.compile_m2d_converter(false);
            measure(duration, || {
                converter.convert_measurements_bit_packed_separate_observables(&input, SHOTS)
            })
        }
        "convert-array" => {
            let input = circuit.compile_sampler_with_seed(false, 42).sample(SHOTS);
            let converter = &mut circuit.compile_m2d_converter(false);
            measure(duration, || {
                converter
                    .convert_measurements_separate_observables(input.view())
                    .unwrap()
            })
        }
        "dem-packed" => {
            let mut sampler = circuit
                .detector_error_model()
                .unwrap()
                .compile_sampler_with_seed(42);
            measure(duration, || sampler.sample_bit_packed(SHOTS))
        }
        _ => panic!("unknown benchmark {case}"),
    }
}

fn main() {
    let mut args = std::env::args().skip(1).filter(|arg| arg != "--bench");
    match args.next().as_deref() {
        Some("--list") => println!("{}", CASES.join("\n")),
        Some("--check") => {
            let circuit = workload();
            let mut out = std::io::stdout().lock();
            out.write_all(
                &circuit
                    .compile_sampler_with_seed(false, 42)
                    .sample_bit_packed(SHOTS),
            )
            .unwrap();
            out.write_all(
                &circuit
                    .compile_detector_sampler_with_seed(42)
                    .sample_bit_packed(SHOTS),
            )
            .unwrap();
        }
        Some(case) => {
            let ms = args.next().map_or(100, |value| value.parse().unwrap());
            let (iterations, elapsed_ns) = run(case, Duration::from_millis(ms));
            println!("{iterations} {elapsed_ns}");
            // Keep this process alive until the driver reads its peak RSS.
            if std::env::var_os("STIM_BENCH_RSS").is_some() {
                std::io::stdin().read_line(&mut String::new()).unwrap();
            }
        }
        None => {
            for case in CASES {
                let (iterations, ns) = run(case, Duration::from_millis(100));
                println!("{case:16} {:>12} ns/iteration", ns / u128::from(iterations));
            }
        }
    }
}
