/**
 * binding_registry.h
 *
 * Provides the REGISTER_OP macro used by kernels/_binding.cpp files.
 * This file is READ-ONLY – do not modify it.
 *
 * Usage in your kernel binding file:
 *
 *   #include "binding_registry.h"
 *
 *   torch::Tensor my_op(torch::Tensor input) { ... }
 *
 *   REGISTER_OP(my_op);
 *
 * The macro registers the op with the global pybind11 module that is
 * assembled by binding.cpp.
 */

#pragma once

#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>
#include <pybind11/pybind11.h>

// Forward declaration of the registration function type
using RegisterFn = void (*)(pybind11::module_&);

// Global registry: a linked list of registration functions
struct OpRegistry {
    RegisterFn fn;
    OpRegistry* next;
    static OpRegistry* head;

    OpRegistry(RegisterFn f) : fn(f), next(head) { head = this; }
};

// Macro to register an op: creates a static OpRegistry entry at file scope
#define REGISTER_OP(op_name)                                              \
    static void _register_##op_name(pybind11::module_& m) {              \
        m.def(#op_name, &op_name);                                        \
    }                                                                     \
    static OpRegistry _registry_##op_name(&_register_##op_name)
