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
    name = "research",
    srcs = ["__init__.py"],
    # strict_deps = True,
    # type_checking = False,
    visibility = ["//visibility:public"],
    deps = [
        ":clipping",
        ":kashin",
        ":misc",
        ":quantization",
    ],
)

py_library(
    name = "clipping",
    srcs = ["clipping.py"],
    # strict_deps = True,
    # type_checking = False,
    deps = [
        # tensorflow dep1,
        "//tensorflow_model_optimization/python/core/internal/tensor_encoding/core:encoding_stage",
    ],
)

py_test(
    name = "clipping_test",
    size = "small",
    srcs = ["clipping_test.py"],
    # type_checking = False,
    deps = [
        ":clipping",
        # absl/testing:parameterized dep1,
        # google/protobuf:use_fast_cpp_protos dep1,  # Automatically added
        # numpy dep1,
        # tensorflow dep1,
        "//tensorflow_model_optimization/python/core/internal/tensor_encoding/testing:test_utils",
    ],
)

py_library(
    name = "kashin",
    srcs = ["kashin.py"],
    # strict_deps = True,
    # type_checking = False,
    deps = [
        # numpy dep1,
        # tensorflow dep1,
        "//tensorflow_model_optimization/python/core/internal/tensor_encoding/core:encoding_stage",
        "//tensorflow_model_optimization/python/core/internal/tensor_encoding/utils:tf_utils",
    ],
)

py_test(
    name = "kashin_test",
    size = "medium",
    srcs = ["kashin_test.py"],
    # type_checking = False,
    deps = [
        ":kashin",
        # absl/testing:parameterized dep1,
        # google/protobuf:use_fast_cpp_protos dep1,  # Automatically added
        # numpy dep1,
        # tensorflow dep1,
        "//tensorflow_model_optimization/python/core/internal/tensor_encoding/testing:test_utils",
    ],
)

py_library(
    name = "quantization",
    srcs = ["quantization.py"],
    # strict_deps = True,
    # type_checking = False,
    deps = [
        # tensorflow dep1,
        "//tensorflow_model_optimization/python/core/internal/tensor_encoding/core:encoding_stage",
        "//tensorflow_model_optimization/python/core/internal/tensor_encoding/utils:tf_utils",
    ],
)

py_test(
    name = "quantization_test",
    size = "small",
    srcs = ["quantization_test.py"],
    # type_checking = False,
    deps = [
        ":quantization",
        # absl/testing:parameterized dep1,
        # google/protobuf:use_fast_cpp_protos dep1,  # Automatically added
        # numpy dep1,
        # tensorflow dep1,
        "//tensorflow_model_optimization/python/core/internal/tensor_encoding/testing:test_utils",
    ],
)

py_library(
    name = "misc",
    srcs = ["misc.py"],
    # strict_deps = True,
    # type_checking = False,
    deps = [
        # tensorflow dep1,
        "//tensorflow_model_optimization/python/core/internal/tensor_encoding/core:encoding_stage",
    ],
)

py_test(
    name = "misc_test",
    size = "small",
    srcs = ["misc_test.py"],
    # type_checking = False,
    deps = [
        ":misc",
        # absl/testing:parameterized dep1,
        # google/protobuf:use_fast_cpp_protos dep1,  # Automatically added
        # numpy dep1,
        # tensorflow dep1,
        "//tensorflow_model_optimization/python/core/internal/tensor_encoding/testing:test_utils",
    ],
)
