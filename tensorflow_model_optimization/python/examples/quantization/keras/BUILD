# Placeholder: load py_binary

package(
    default_applicable_licenses = ["//tensorflow_model_optimization:license"],
)

licenses(["notice"])

py_binary(
    name = "mnist_cnn",
    srcs = [
        "mnist_cnn.py",
    ],
    # type_checking = False,
    deps = [
        # google/protobuf:use_fast_cpp_protos dep1,  # Automatically added
        # tensorflow dep1,
        "//tensorflow_model_optimization/python/core/keras:compat",
        "//tensorflow_model_optimization/python/core/quantization/keras:quantize",
    ],
)

py_binary(
    name = "mnist_cnn_cont_quant",
    srcs = [
        "mnist_cnn_cont_quant.py",
    ],
    # type_checking = False,
    deps = [
        # google/protobuf:use_fast_cpp_protos dep1,  # Automatically added
        # numpy dep1,
        # tensorflow dep1,
        "//tensorflow_model_optimization/python/core/keras:compat",
        "//tensorflow_model_optimization/python/core/quantization/keras:quantize",
    ],
)
