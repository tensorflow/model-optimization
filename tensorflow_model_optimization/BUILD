# Description:
#
#  TensorFlow Optimization is a repository for the training-time
#  portion of the Tensorflow Model Optimization Toolkit,
#  used to optimize machine learning models for deployment and execution.
#
#  https://github.com/tensorflow/model-optimization

# Placeholder: load py_binary
# Placeholder: load py_library
load("@rules_license//rules:license.bzl", "license")

package(
    default_applicable_licenses = [":license"],
    default_visibility = ["//visibility:public"],
)

license(
    name = "license",
    license_kinds = ["@rules_license//licenses/spdx:Apache-2.0"],
)

licenses(["notice"])

exports_files(["LICENSE"])

py_library(
    name = "tensorflow_model_optimization",
    srcs = ["__init__.py"],
    # strict_deps = True,
    # type_checking = False,
    deps = [
        # distutils dep1,
        "//tensorflow_model_optimization/python",  # buildcleaner: keep
        "//tensorflow_model_optimization/python/core:version",
        "//tensorflow_model_optimization/python/core/api",
    ],
)

py_binary(
    name = "build_docs",
    srcs = ["build_docs.py"],
    # type_checking = False,
    deps = [
        # absl:app dep1,
        # absl/flags dep1,
        # google/protobuf:use_fast_cpp_protos dep1,  # Automatically added
        # tensorflow_docs/api_generator:generate_lib dep1,
        "//third_party/tensorflow_model_optimization",
    ],
)
