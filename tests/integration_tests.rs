//! Integration tests for LogosQ Hardware Integrator

use logosq_hardware_integrator::*;
use std::collections::HashMap;

#[test]
fn test_circuit_builder_basic() {
    let circuit = Circuit::new(2).h(0).cx(0, 1).measure_all();
    
    assert_eq!(circuit.num_qubits(), 2);
    assert_eq!(circuit.gate_count(), 2);
}

#[test]
fn test_circuit_builder_complex() {
    let circuit = Circuit::new(4)
        .h(0)
        .h(1)
        .h(2)
        .h(3)
        .cx(0, 1)
        .cx(1, 2)
        .cx(2, 3)
        .rz(0, std::f64::consts::PI / 4.0)
        .rz(1, std::f64::consts::PI / 2.0)
        .measure_all();
    
    assert_eq!(circuit.num_qubits(), 4);
    assert_eq!(circuit.gate_count(), 9);
}

#[test]
fn test_circuit_depth_calculation() {
    // Simple parallel circuit: H on all qubits
    let circuit = Circuit::new(3).h(0).h(1).h(2);
    assert_eq!(circuit.depth(), 1);
    
    // Sequential circuit on single qubit
    let circuit = Circuit::new(1).h(0).x(0).sx(0);
    assert_eq!(circuit.depth(), 3);
    
    // Mixed circuit
    let circuit = Circuit::new(2).h(0).h(1).cx(0, 1);
    assert_eq!(circuit.depth(), 2);
}

#[test]
#[should_panic(expected = "out of range")]
fn test_circuit_invalid_qubit_panics() {
    Circuit::new(2).h(5);
}

#[test]
#[should_panic(expected = "Control and target must differ")]
fn test_circuit_cx_same_qubit_panics() {
    Circuit::new(2).cx(0, 0);
}

#[test]
fn test_job_result_counts() {
    let mut counts = HashMap::new();
    counts.insert("00".to_string(), 500);
    counts.insert("11".to_string(), 500);
    
    let result = JobResult {
        job_id: "test-job".to_string(),
        counts,
        execution_time_ms: 1000,
        device: "test_device".to_string(),
    };
    
    assert_eq!(result.total_shots(), 1000);
    assert_eq!(result.device(), "test_device");
}

#[test]
fn test_job_result_probabilities() {
    let mut counts = HashMap::new();
    counts.insert("00".to_string(), 250);
    counts.insert("01".to_string(), 250);
    counts.insert("10".to_string(), 250);
    counts.insert("11".to_string(), 250);
    
    let result = JobResult {
        job_id: "test".to_string(),
        counts,
        execution_time_ms: 100,
        device: "test".to_string(),
    };
    
    let probs = result.probabilities();
    assert!((probs["00"] - 0.25).abs() < 0.001);
    assert!((probs["01"] - 0.25).abs() < 0.001);
    assert!((probs["10"] - 0.25).abs() < 0.001);
    assert!((probs["11"] - 0.25).abs() < 0.001);
}

#[test]
fn test_job_result_skewed_distribution() {
    let mut counts = HashMap::new();
    counts.insert("00".to_string(), 900);
    counts.insert("11".to_string(), 100);
    
    let result = JobResult {
        job_id: "test".to_string(),
        counts,
        execution_time_ms: 100,
        device: "test".to_string(),
    };
    
    let probs = result.probabilities();
    assert!((probs["00"] - 0.9).abs() < 0.001);
    assert!((probs["11"] - 0.1).abs() < 0.001);
}

#[test]
fn test_job_status_variants() {
    let queued = JobStatus::Queued;
    let running = JobStatus::Running;
    let completed = JobStatus::Completed;
    let failed = JobStatus::Failed { message: "test error".to_string() };
    
    assert_eq!(queued, JobStatus::Queued);
    assert_eq!(running, JobStatus::Running);
    assert_eq!(completed, JobStatus::Completed);
    
    if let JobStatus::Failed { message } = failed {
        assert_eq!(message, "test error");
    } else {
        panic!("Expected Failed variant");
    }
}

#[test]
fn test_job_status_equality() {
    assert_eq!(JobStatus::Queued, JobStatus::Queued);
    assert_eq!(JobStatus::Running, JobStatus::Running);
    assert_eq!(JobStatus::Completed, JobStatus::Completed);
    assert_ne!(JobStatus::Queued, JobStatus::Running);
}

#[test]
fn test_job_result_empty_counts() {
    let result = JobResult {
        job_id: "empty".to_string(),
        counts: HashMap::new(),
        execution_time_ms: 0,
        device: "test".to_string(),
    };
    
    assert_eq!(result.total_shots(), 0);
    assert!(result.probabilities().is_empty());
}

#[test]
fn test_hardware_error_display() {
    let err = HardwareError::NetworkError {
        message: "Connection refused".to_string(),
        source: None,
    };
    assert!(err.to_string().contains("Connection refused"));
    
    let err = HardwareError::AuthenticationFailed;
    assert!(err.to_string().contains("Authentication"));
    
    let err = HardwareError::QueueTimeout { timeout_secs: 3600 };
    assert!(err.to_string().contains("3600"));
    
    let err = HardwareError::CalibrationDrift {
        device: "ibm_test".to_string(),
        fidelity: 0.95,
    };
    assert!(err.to_string().contains("ibm_test"));
}

#[test]
fn test_circuit_serialization() {
    let circuit = Circuit::new(2).h(0).cx(0, 1).measure_all();
    
    // Test that circuit can be serialized
    let json = serde_json::to_string(&circuit).unwrap();
    assert!(json.contains("num_qubits"));
    
    // Test deserialization
    let deserialized: Circuit = serde_json::from_str(&json).unwrap();
    assert_eq!(deserialized.num_qubits(), 2);
    assert_eq!(deserialized.gate_count(), 2);
}

#[test]
fn test_bell_state_circuit() {
    // Standard Bell state preparation
    let circuit = Circuit::new(2)
        .h(0)
        .cx(0, 1)
        .measure_all();
    
    assert_eq!(circuit.num_qubits(), 2);
    assert_eq!(circuit.gate_count(), 2);
    assert_eq!(circuit.depth(), 2);
}

#[test]
fn test_ghz_state_circuit() {
    // 4-qubit GHZ state
    let circuit = Circuit::new(4)
        .h(0)
        .cx(0, 1)
        .cx(1, 2)
        .cx(2, 3)
        .measure_all();
    
    assert_eq!(circuit.num_qubits(), 4);
    assert_eq!(circuit.gate_count(), 4);
}

#[cfg(feature = "ibm")]
mod ibm_tests {
    use super::*;

    #[tokio::test]
    async fn test_ibm_backend_creation_fails_without_env() {
        // Should fail without IBM_QUANTUM_TOKEN set
        std::env::remove_var("IBM_QUANTUM_TOKEN");
        let result = IbmBackend::new_from_env().await;
        assert!(result.is_err());
    }
}

#[cfg(feature = "ionq")]
mod ionq_tests {
    use super::*;

    #[tokio::test]
    async fn test_ionq_backend_creation_fails_without_env() {
        std::env::remove_var("IONQ_API_KEY");
        let result = IonqBackend::new_from_env().await;
        assert!(result.is_err());
    }
}
