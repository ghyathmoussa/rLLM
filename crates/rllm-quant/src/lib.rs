pub mod schema;

#[cfg(feature = "candle-backend")]
pub mod gguf;
#[cfg(feature = "candle-backend")]
pub mod int8;
#[cfg(feature = "candle-backend")]
pub mod method;
#[cfg(feature = "candle-backend")]
pub mod mxfp;
#[cfg(feature = "candle-backend")]
pub mod nvfp;
#[cfg(feature = "candle-backend")]
pub mod packed;
#[cfg(feature = "candle-backend")]
pub mod qtensor;
#[cfg(feature = "candle-backend")]
pub mod unquant;

#[cfg(feature = "candle-backend")]
pub use gguf::{GgufLinear, GgufMethodFactory};
#[cfg(feature = "candle-backend")]
pub use int8::{Int8Linear, Int8WeightOnlyFactory};
#[cfg(feature = "candle-backend")]
pub use method::{LinearMethod, QuantMethodFactory, WeightSource, factory_from_config};
#[cfg(feature = "candle-backend")]
pub use mxfp::{MxfpLinear, MxfpWeightOnlyFactory};
#[cfg(feature = "candle-backend")]
pub use nvfp::{NvfpLinear, NvfpWeightOnlyFactory};
#[cfg(feature = "candle-backend")]
pub use packed::{
    Fp8WeightOnlyFactory, Fp8WeightOnlyLinear, PackedLinear, PackedLinearFactory, dequantize_awq,
    dequantize_gptq,
};
#[cfg(feature = "candle-backend")]
pub use qtensor::QuantTensor;
pub use schema::QuantSchema;
#[cfg(feature = "candle-backend")]
pub use unquant::{UnquantizedFactory, UnquantizedLinear};

#[cfg(all(test, feature = "cuda"))]
pub(crate) fn cuda_test_device() -> Option<candle_core::Device> {
    match candle_core::Device::new_cuda(0) {
        Ok(device) => Some(device),
        Err(error) if std::env::var("RLLM_REQUIRE_CUDA").as_deref() == Ok("1") => {
            panic!("RLLM_REQUIRE_CUDA=1 but CUDA device 0 is unavailable: {error}");
        }
        Err(error) => {
            eprintln!("skipping CUDA test because device 0 is unavailable: {error}");
            None
        }
    }
}
