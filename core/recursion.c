#define PY_SSIZE_T_CLEAN
#include <Python.h>

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* log(exp(a) + exp(b)), including impossible (-inf) states. */
static double
logadd(double a, double b)
{
    if (a == -INFINITY) {
        return b;
    }
    if (b == -INFINITY) {
        return a;
    }
    if (a > b) {
        return a + log1p(exp(b - a));
    }
    return b + log1p(exp(a - b));
}

static int
is_double_format(const char *format)
{
    return format != NULL &&
           (strcmp(format, "d") == 0 || strcmp(format, "@d") == 0 ||
            strcmp(format, "=d") == 0);
}

static int
check_matrix(const Py_buffer *view, const char *name, Py_ssize_t *k,
             Py_ssize_t *n)
{
    if (view->ndim != 2 || view->shape == NULL || view->shape[0] < 0 ||
        view->shape[1] < 0 || view->itemsize != (Py_ssize_t)sizeof(double) ||
        !is_double_format(view->format)) {
        PyErr_Format(PyExc_TypeError,
                     "%s must be a C-contiguous float64 buffer with shape (K, N)",
                     name);
        return 0;
    }
    *k = view->shape[0];
    *n = view->shape[1];
    return 1;
}

static int
check_vector(const Py_buffer *view, Py_ssize_t expected)
{
    if (view->ndim != 1 || view->shape == NULL || view->shape[0] != expected ||
        view->itemsize != (Py_ssize_t)sizeof(double) ||
        !is_double_format(view->format)) {
        PyErr_Format(PyExc_TypeError,
                     "log_config_weights must be a C-contiguous float64 buffer with shape (%zd,)",
                     expected);
        return 0;
    }
    return 1;
}

static PyObject *
log_evidence(PyObject *self, PyObject *args)
{
    Py_buffer spike = {0}, slab = {0}, weights = {0};
    PyObject *spike_obj, *slab_obj, *weights_obj;
    Py_ssize_t k, n, slab_k, slab_n;
    Py_ssize_t local_bytes, numerator_bytes;
    PyObject *local_obj = NULL, *numerator_obj = NULL, *result = NULL;
    double *states = NULL, *adjoint = NULL, *previous = NULL;
    const double *spike_data, *slab_data, *weight_data;
    double *local_data, *numerator_data;
    Py_ssize_t source, column, count;

    (void)self;
    if (!PyArg_ParseTuple(args, "OOO:log_evidence", &spike_obj, &slab_obj,
                          &weights_obj)) {
        return NULL;
    }
    if (PyObject_GetBuffer(spike_obj, &spike,
                           PyBUF_C_CONTIGUOUS | PyBUF_FORMAT | PyBUF_ND) < 0 ||
        PyObject_GetBuffer(slab_obj, &slab,
                           PyBUF_C_CONTIGUOUS | PyBUF_FORMAT | PyBUF_ND) < 0 ||
        PyObject_GetBuffer(weights_obj, &weights,
                           PyBUF_C_CONTIGUOUS | PyBUF_FORMAT | PyBUF_ND) < 0) {
        goto done;
    }
    if (!check_matrix(&spike, "log_spike", &k, &n) ||
        !check_matrix(&slab, "log_slab", &slab_k, &slab_n) ||
        slab_k != k || slab_n != n || !check_vector(&weights, k + 1)) {
        if (PyErr_Occurred() == NULL) {
            PyErr_SetString(PyExc_ValueError,
                            "log_spike and log_slab must have the same shape");
        }
        goto done;
    }
    if (n > PY_SSIZE_T_MAX / (Py_ssize_t)sizeof(double) ||
        (k != 0 && n > PY_SSIZE_T_MAX / k) ||
        k * n > PY_SSIZE_T_MAX / (Py_ssize_t)sizeof(double)) {
        PyErr_SetString(PyExc_OverflowError, "output buffer is too large");
        goto done;
    }
    local_bytes = n * (Py_ssize_t)sizeof(double);
    numerator_bytes = k * n * (Py_ssize_t)sizeof(double);
    local_obj = PyBytes_FromStringAndSize(NULL, local_bytes);
    numerator_obj = PyBytes_FromStringAndSize(NULL, numerator_bytes);
    if (local_obj == NULL || numerator_obj == NULL) {
        goto done;
    }
    if ((size_t)(k + 1) > SIZE_MAX / (size_t)(k + 1) ||
        (size_t)(k + 1) * (size_t)(k + 1) > SIZE_MAX / sizeof(double)) {
        PyErr_NoMemory();
        goto done;
    }
    states = PyMem_Malloc((size_t)(k + 1) * (size_t)(k + 1) * sizeof(double));
    adjoint = PyMem_Malloc((size_t)(k + 1) * sizeof(double));
    previous = PyMem_Malloc((size_t)(k + 1) * sizeof(double));
    if (states == NULL || adjoint == NULL || previous == NULL) {
        PyErr_NoMemory();
        goto done;
    }

    spike_data = (const double *)spike.buf;
    slab_data = (const double *)slab.buf;
    weight_data = (const double *)weights.buf;
    local_data = (double *)PyBytes_AS_STRING(local_obj);
    numerator_data = (double *)PyBytes_AS_STRING(numerator_obj);

    /*
     * Forward coefficients are cardinality-indexed log sums.  The reverse
     * pass differentiates that recurrence in the log semiring, yielding every
     * source's Z_k=1 numerator without K leave-one-out recursions.
     */
    Py_BEGIN_ALLOW_THREADS
    for (column = 0; column < n; ++column) {
        double *forward = states;
        forward[0] = 0.0;
        for (count = 1; count <= k; ++count) {
            forward[count] = -INFINITY;
        }
        for (source = 0; source < k; ++source) {
            double s0 = spike_data[source * n + column];
            double s1 = slab_data[source * n + column];
            double *next = states + (source + 1) * (k + 1);
            next[0] = forward[0] + s0;
            for (count = 1; count <= source + 1; ++count) {
                next[count] = logadd(forward[count] + s0,
                                     forward[count - 1] + s1);
            }
            for (count = source + 2; count <= k; ++count) {
                next[count] = -INFINITY;
            }
            forward = next;
        }
        adjoint[0] = weight_data[0];
        for (count = 1; count <= k; ++count) {
            adjoint[count] = weight_data[count];
        }
        local_data[column] = -INFINITY;
        for (count = 0; count <= k; ++count) {
            local_data[column] = logadd(local_data[column], forward[count] + weight_data[count]);
        }
        for (source = k; source-- > 0;) {
            double s0 = spike_data[source * n + column];
            double s1 = slab_data[source * n + column];
            double numerator = -INFINITY;
            const double *prefix = states + source * (k + 1);
            for (count = 0; count <= source; ++count) {
                previous[count] = logadd(adjoint[count] + s0,
                                          adjoint[count + 1] + s1);
                numerator = logadd(numerator, adjoint[count + 1] + s1 + prefix[count]);
            }
            numerator_data[source * n + column] = numerator;
            {
                double *swap = adjoint;
                adjoint = previous;
                previous = swap;
            }
        }
    }
    Py_END_ALLOW_THREADS

    result = PyTuple_Pack(2, local_obj, numerator_obj);
done:
    PyMem_Free(states);
    PyMem_Free(adjoint);
    PyMem_Free(previous);
    Py_XDECREF(local_obj);
    Py_XDECREF(numerator_obj);
    PyBuffer_Release(&spike);
    PyBuffer_Release(&slab);
    PyBuffer_Release(&weights);
    return result;
}

static PyMethodDef core_methods[] = {
    {"log_evidence", log_evidence, METH_VARARGS,
     "Compute log evidence and source-inclusion numerators from float64 buffers."},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef core_module = {
    PyModuleDef_HEAD_INIT, "_core", "Stable cardinality recursion.", -1,
    core_methods, NULL, NULL, NULL, NULL
};

PyMODINIT_FUNC
PyInit__core(void)
{
    return PyModule_Create(&core_module);
}
