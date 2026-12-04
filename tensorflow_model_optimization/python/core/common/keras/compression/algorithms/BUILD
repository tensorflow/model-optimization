# Placeholder: load py_library
# Placeholder: load py_test

package(
    default_applicable_licenses = ["//tensorflow_model_optimization:license"],
    default_visibility = ["//visibility:private"],
)

licenses(["notice"])

py_library(
    name = "epr",
    srcs = ["epr.py"],
    # type_checking = True,
    deps = [
        # tensorflow dep1,
        # tensorflow_compression dep1,
        "//tensorflow_model_optimization/python/core/common/keras/compression:algorithm",
        "//tensorflow_model_optimization/python/core/keras:compat",
    ],
)

py_test(
    name = "epr_test",
    timeout = "long",
    srcs = ["epr_test.py"],
    shard_count = 4,
    tags = [
        "manual",  # TODO(b/284376360): Remove manual after resolve kokoro test deps issue.
        "requires-net:external",
    ],
    # type_checking = True,
    deps = [
        ":epr",
        # absl/testing:parameterized dep1,
        # google/protobuf:use_fast_cpp_protos dep1,  # Automatically added
        # tensorflow dep1,
        "//tensorflow_model_optimization/python/core/keras:compat",
    ],
)

py_library(
    name = "same_training_and_inference",
    srcs = ["same_training_and_inference.py"],
    # type_checking = True,
    deps = [
        # tensorflow dep1,
        "//tensorflow_model_optimization/python/core/common/keras/compression:algorithm",
        "//tensorflow_model_optimization/python/core/keras:compat",
    ],
)

py_test(
    name = "same_training_and_inference_test",
    timeout = "long",
    srcs = ["same_training_and_inference_test.py"],
    tags = ["requires-net:external"],
    # type_checking = True,
    deps = [
        ":same_training_and_inference",
        # google/protobuf:use_fast_cpp_protos dep1,  # Automatically added
        # tensorflow dep1,
        "//tensorflow_model_optimization/python/core/keras:compat",
        "//tensorflow_model_optimization/python/core/keras/testing:test_utils_mnist",
    ],
)

py_library(
    name = "different_training_and_inference",
    srcs = ["different_training_and_inference.py"],
    # type_checking = True,
    deps = [
        # tensorflow dep1,
        "//tensorflow_model_optimization/python/core/common/keras/compression:algorithm",
        "//tensorflow_model_optimization/python/core/keras:compat",
    ],
)

py_test(
    name = "different_training_and_inference_test",
    timeout = "long",
    srcs = ["different_training_and_inference_test.py"],
    tags = ["requires-net:external"],
    # type_checking = True,
    deps = [
        ":different_training_and_inference",
        # google/protobuf:use_fast_cpp_protos dep1,  # Automatically added
        # tensorflow dep1,
        "//tensorflow_model_optimization/python/core/keras:compat",
        "//tensorflow_model_optimization/python/core/keras/testing:test_utils_mnist",
    ],
)

py_library(
    name = "bias_only",
    srcs = ["bias_only.py"],
    # type_checking = True,
    deps = [
        # tensorflow dep1,
        "//tensorflow_model_optimization/python/core/common/keras/compression:algorithm",
        "//tensorflow_model_optimization/python/core/keras:compat",
    ],
)

py_test(
    name = "bias_only_test",
    timeout = "long",
    srcs = ["bias_only_test.py"],
    tags = ["requires-net:external"],
    # type_checking = True,
    deps = [
        ":bias_only",
        # google/protobuf:use_fast_cpp_protos dep1,  # Automatically added
        # tensorflow dep1,
        "//tensorflow_model_optimization/python/core/keras:compat",
        "//tensorflow_model_optimization/python/core/keras/testing:test_utils_mnist",
    ],
)

py_library(
    name = "weight_clustering",
    srcs = ["weight_clustering.py"],
    # type_checking = True,
    deps = [
        # tensorflow dep1,
        "//tensorflow_model_optimization/python/core/clustering/keras:cluster_config",
        "//tensorflow_model_optimization/python/core/clustering/keras:clustering_centroids",
        "//tensorflow_model_optimization/python/core/clustering/keras:clustering_registry",
        "//tensorflow_model_optimization/python/core/common/keras/compression:algorithm",
        "//tensorflow_model_optimization/python/core/keras:compat",
    ],
)

py_test(
    name = "weight_clustering_test",
    srcs = ["weight_clustering_test.py"],
    tags = ["requires-net:external"],
    # type_checking = True,
    deps = [
        ":weight_clustering",
        # google/protobuf:use_fast_cpp_protos dep1,  # Automatically added
        # tensorflow dep1,
        "//tensorflow_model_optimization/python/core/clustering/keras:cluster_config",
        "//tensorflow_model_optimization/python/core/keras:compat",
    ],
)

py_library(
    name = "periodical_update_and_scheduling",
    srcs = ["periodical_update_and_scheduling.py"],
    # type_checking = True,
    deps = [
        # tensorflow dep1,
        "//tensorflow_model_optimization/python/core/common/keras/compression:algorithm",
        "//tensorflow_model_optimization/python/core/keras:compat",
    ],
)

py_test(
    name = "periodical_update_and_scheduling_test",
    timeout = "long",
    srcs = ["periodical_update_and_scheduling_test.py"],
    tags = ["requires-net:external"],
    # type_checking = True,
    deps = [
        ":periodical_update_and_scheduling",
        # google/protobuf:use_fast_cpp_protos dep1,  # Automatically added
        # tensorflow dep1,
        "//tensorflow_model_optimization/python/core/keras:compat",
        "//tensorflow_model_optimization/python/core/keras/testing:test_utils_mnist",
    ],
)
