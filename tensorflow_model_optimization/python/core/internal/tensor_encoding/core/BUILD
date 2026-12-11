# Placeholder: load py_library
# Placeholder: load py_test

package(
    default_applicable_licenses = ["//tensorflow_model_optimization:license"],
    default_visibility = [
        "//tensorflow_model_optimization/python/core/internal/tensor_encoding:__subpackages__",
    ],
)

licenses(["notice"])

py_library(
    name = "core",
    srcs = ["__init__.py"],
    # strict_deps = True,
    # type_checking = False,
    visibility = ["//visibility:public"],
    deps = [
        ":core_encoder",
        ":encoding_stage",
        ":gather_encoder",
        ":simple_encoder",
    ],
)

py_library(
    name = "core_encoder",
    srcs = ["core_encoder.py"],
    # strict_deps = True,
    # type_checking = False,
    deps = [
        ":encoding_stage",
        # six dep1,
        # tensorflow dep1,
        "//tensorflow_model_optimization/python/core/internal/tensor_encoding/utils:py_utils",
    ],
)

py_test(
    name = "core_encoder_test",
    size = "small",
    srcs = ["core_encoder_test.py"],
    # type_checking = False,
    deps = [
        ":core_encoder",
        ":encoding_stage",
        # google/protobuf:use_fast_cpp_protos dep1,  # Automatically added
        # numpy dep1,
        # tensorflow dep1,
        "//tensorflow_model_optimization/python/core/internal/tensor_encoding/testing:test_utils",
    ],
)

py_library(
    name = "encoding_stage",
    srcs = ["encoding_stage.py"],
    # strict_deps = True,
    # type_checking = False,
    deps = [
        # six dep1,
        # tensorflow dep1,
    ],
)

py_test(
    name = "encoding_stage_test",
    size = "small",
    srcs = ["encoding_stage_test.py"],
    # type_checking = False,
    deps = [
        ":encoding_stage",
        # absl/testing:parameterized dep1,
        # google/protobuf:use_fast_cpp_protos dep1,  # Automatically added
        # numpy dep1,
        # tensorflow dep1,
        "//tensorflow_model_optimization/python/core/internal/tensor_encoding/testing:test_utils",
    ],
)

py_library(
    name = "gather_encoder",
    srcs = ["gather_encoder.py"],
    # strict_deps = True,
    # type_checking = False,
    deps = [
        ":core_encoder",
        # tensorflow dep1,
        "//tensorflow_model_optimization/python/core/internal/tensor_encoding/utils:py_utils",
    ],
)

py_test(
    name = "gather_encoder_test",
    size = "small",
    srcs = ["gather_encoder_test.py"],
    # type_checking = False,
    deps = [
        ":core_encoder",
        ":encoding_stage",
        ":gather_encoder",
        # absl/testing:parameterized dep1,
        # google/protobuf:use_fast_cpp_protos dep1,  # Automatically added
        # numpy dep1,
        # tensorflow dep1,
        # python/framework:test_lib tensorflow dep2,
        "//tensorflow_model_optimization/python/core/internal/tensor_encoding/testing:test_utils",
    ],
)

py_library(
    name = "simple_encoder",
    srcs = ["simple_encoder.py"],
    # strict_deps = True,
    # type_checking = False,
    deps = [
        ":core_encoder",
        # tensorflow dep1,
        "//tensorflow_model_optimization/python/core/internal/tensor_encoding/utils:py_utils",
    ],
)

py_test(
    name = "simple_encoder_test",
    size = "small",
    srcs = ["simple_encoder_test.py"],
    # type_checking = False,
    deps = [
        ":core_encoder",
        ":simple_encoder",
        # absl/testing:parameterized dep1,
        # google/protobuf:use_fast_cpp_protos dep1,  # Automatically added
        # tensorflow dep1,
        # python/framework:test_lib tensorflow dep2,
        "//tensorflow_model_optimization/python/core/internal/tensor_encoding/testing:test_utils",
    ],
)
