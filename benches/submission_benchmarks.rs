//! Benchmarks for LogosQ Hardware Integrator

use criterion::{black_box, criterion_group, criterion_main, Criterion, BenchmarkId};
use logosq_hardware_integrator::*;
use std::collections::HashMap;

fn bench_circuit_construction(c: &mut Criterion) {
    let mut group = c.benchmark_group("circuit_construction");
    
    for num_qubits in [2, 4, 8, 16, 32].iter() {
        group.bench_with_input(
            BenchmarkId::new("bell_like", num_qubits),
            num_qubits,
            |b, &n| {
                b.iter(|| {
                    let mut circuit = Circuit::new(n);
                    for i in 0..n {
                        circuit = circuit.h(i);
                    }
                    for i in 0..n-1 {
                        circuit = circuit.cx(i, i + 1);
                    }
                    black_box(circuit.measure_all())
                });
            },
        );
    }
    
    group.finish();
}

fn bench_circuit_depth_calculation(c: &mut Criterion) {
    let mut group = c.benchmark_group("circuit_depth");
    
    for depth in [10, 50, 100, 500].iter() {
        group.bench_with_input(
            BenchmarkId::new("sequential", depth),
            depth,
            |b, &d| {
                // Build a circuit with known depth
                let mut circuit = Circuit::new(2);
                for _ in 0..d {
                    circuit = circuit.h(0).cx(0, 1);
                }
                
                b.iter(|| {
                    black_box(circuit.depth())
                });
            },
        );
    }
    
    group.finish();
}

fn bench_result_probability_calculation(c: &mut Criterion) {
    let mut group = c.benchmark_group("result_probabilities");
    
    for num_states in [4, 16, 64, 256].iter() {
        group.bench_with_input(
            BenchmarkId::new("states", num_states),
            num_states,
            |b, &n| {
                let mut counts = HashMap::new();
                for i in 0..n {
                    let bitstring = format!("{:08b}", i);
                    counts.insert(bitstring, 100u64);
                }
                
                // Calculate probabilities inline since JobResult fields may be private
                let total: u64 = counts.values().sum();
                
                b.iter(|| {
                    let probs: HashMap<String, f64> = counts
                        .iter()
                        .map(|(k, v)| (k.clone(), *v as f64 / total as f64))
                        .collect();
                    black_box(probs)
                });
            },
        );
    }
    
    group.finish();
}

fn bench_circuit_serialization(c: &mut Criterion) {
    let mut group = c.benchmark_group("serialization");
    
    for num_gates in [10, 50, 100, 500].iter() {
        group.bench_with_input(
            BenchmarkId::new("gates", num_gates),
            num_gates,
            |b, &n| {
                let mut circuit = Circuit::new(10);
                for i in 0..n {
                    circuit = circuit.h(i % 10);
                }
                
                b.iter(|| {
                    let json = serde_json::to_string(&circuit).unwrap();
                    black_box(json)
                });
            },
        );
    }
    
    group.finish();
}

fn bench_circuit_deserialization(c: &mut Criterion) {
    let mut group = c.benchmark_group("deserialization");
    
    for num_gates in [10, 50, 100, 500].iter() {
        group.bench_with_input(
            BenchmarkId::new("gates", num_gates),
            num_gates,
            |b, &n| {
                let mut circuit = Circuit::new(10);
                for i in 0..n {
                    circuit = circuit.h(i % 10);
                }
                let json = serde_json::to_string(&circuit).unwrap();
                
                b.iter(|| {
                    let c: Circuit = serde_json::from_str(&json).unwrap();
                    black_box(c)
                });
            },
        );
    }
    
    group.finish();
}

criterion_group!(
    benches,
    bench_circuit_construction,
    bench_circuit_depth_calculation,
    bench_result_probability_calculation,
    bench_circuit_serialization,
    bench_circuit_deserialization,
);

criterion_main!(benches);
