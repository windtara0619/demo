/**
 * binding.cpp
 *
 * Python extension entry point.
 * Assembles all registered ops from kernels/*_binding.cpp into the
 * `cuda_extension` Python module.
 *
 * This file is READ-ONLY – do not modify it.
 * Do not add any ops directly here; use REGISTER_OP in your binding files.
 */

#include <pybind11/pybind11.h>
#include "binding_registry.h"

namespace py = pybind11;

// Initialise the linked list head
OpRegistry* OpRegistry::head = nullptr;

PYBIND11_MODULE(cuda_extension, m) {
    m.doc() = "CUDA-Agent custom kernel extension";

    // Walk the registry and call each registration function
    for (OpRegistry* reg = OpRegistry::head; reg != nullptr; reg = reg->next) {
        reg->fn(m);
    }
}
