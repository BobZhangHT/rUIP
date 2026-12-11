/* Float64 buffer kernels for scalar historical borrowing.
 * Validate Python inputs with the GIL held, then release it for numerical loops.
 */
#define PY_SSIZE_T_CLEAN
#include <Python.h>

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#ifndef M_SQRT1_2
#define M_SQRT1_2 0.70710678118654752440
#endif

#define SQRT_2PI 2.50662827463100050241
#define DOUBLE_BUFFER_FLAGS (PyBUF_C_CONTIGUOUS | PyBUF_FORMAT | PyBUF_ND)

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

static double
normal_cdf(double z)
{
    return 0.5 * erfc(-z * M_SQRT1_2);
}

static double
normal_pdf(double x, double mu, double var)
{
    double diff = x - mu;
    return exp(-0.5 * diff * diff / var) / (SQRT_2PI * sqrt(var));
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
check_vector_len(const Py_buffer *view, const char *name, Py_ssize_t expected)
{
    if (view->ndim != 1 || view->shape == NULL || view->shape[0] != expected ||
        view->itemsize != (Py_ssize_t)sizeof(double) ||
        !is_double_format(view->format)) {
        PyErr_Format(PyExc_TypeError,
                     "%s must be a C-contiguous float64 buffer with shape (%zd,)",
                     name, expected);
        return 0;
    }
    return 1;
}

static int
check_vector_any(const Py_buffer *view, const char *name, Py_ssize_t *n)
{
    if (view->ndim != 1 || view->shape == NULL || view->shape[0] < 0 ||
        view->itemsize != (Py_ssize_t)sizeof(double) ||
        !is_double_format(view->format)) {
        PyErr_Format(PyExc_TypeError,
                     "%s must be a C-contiguous 1D float64 buffer", name);
        return 0;
    }
    *n = view->shape[0];
    return 1;
}

/* 1. O(K^2) forward-backward cardinality recursion in the log semiring. */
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
    if (PyObject_GetBuffer(spike_obj, &spike, DOUBLE_BUFFER_FLAGS) < 0 ||
        PyObject_GetBuffer(slab_obj, &slab, DOUBLE_BUFFER_FLAGS) < 0 ||
        PyObject_GetBuffer(weights_obj, &weights, DOUBLE_BUFFER_FLAGS) < 0) {
        goto done;
    }
    if (!check_matrix(&spike, "log_spike", &k, &n) ||
        !check_matrix(&slab, "log_slab", &slab_k, &slab_n) ||
        slab_k != k || slab_n != n ||
        !check_vector_len(&weights, "log_config_weights", k + 1)) {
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
        for (count = 0; count <= k; ++count) {
            adjoint[count] = weight_data[count];
        }
        local_data[column] = -INFINITY;
        for (count = 0; count <= k; ++count) {
            local_data[column] = logadd(local_data[column],
                                        forward[count] + weight_data[count]);
        }
        for (source = k; source-- > 0;) {
            double s0 = spike_data[source * n + column];
            double s1 = slab_data[source * n + column];
            double numerator = -INFINITY;
            const double *prefix = states + source * (k + 1);
            for (count = 0; count <= source; ++count) {
                previous[count] = logadd(adjoint[count] + s0,
                                         adjoint[count + 1] + s1);
                numerator = logadd(numerator,
                                   adjoint[count + 1] + s1 + prefix[count]);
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

/* 2. Gauss-Hermite convolution of Normal(0, sd^2) + Student-t_nu(0, scale). */
static PyObject *
slab_t_convolve(PyObject *self, PyObject *args)
{
    Py_buffer x_buf = {0}, z_buf = {0}, p_buf = {0};
    PyObject *x_obj, *z_obj, *p_obj;
    double sd, scale, nu;
    Py_ssize_t n, m, m_p, i, j;
    PyObject *out_obj = NULL;
    const double *x_data, *z_data, *p_data;
    double *out_data;

    (void)self;
    if (!PyArg_ParseTuple(args, "OdddOO:slab_t_convolve", &x_obj, &sd, &scale,
                          &nu, &z_obj, &p_obj)) {
        return NULL;
    }
    if (PyObject_GetBuffer(x_obj, &x_buf, DOUBLE_BUFFER_FLAGS) < 0 ||
        PyObject_GetBuffer(z_obj, &z_buf, DOUBLE_BUFFER_FLAGS) < 0 ||
        PyObject_GetBuffer(p_obj, &p_buf, DOUBLE_BUFFER_FLAGS) < 0) {
        goto done;
    }
    if (!check_vector_any(&x_buf, "x", &n) ||
        !check_vector_any(&z_buf, "gh_z", &m) ||
        !check_vector_any(&p_buf, "gh_p", &m_p) || m != m_p) {
        if (PyErr_Occurred() == NULL) {
            PyErr_SetString(PyExc_ValueError,
                            "gh_z and gh_p must have equal length");
        }
        goto done;
    }
    out_obj = PyBytes_FromStringAndSize(NULL, n * (Py_ssize_t)sizeof(double));
    if (out_obj == NULL) {
        goto done;
    }
    x_data = (const double *)x_buf.buf;
    z_data = (const double *)z_buf.buf;
    p_data = (const double *)p_buf.buf;
    out_data = (double *)PyBytes_AS_STRING(out_obj);

    Py_BEGIN_ALLOW_THREADS
    if (!isfinite(nu)) {
        double var = sd * sd + scale * scale;
        double inv_norm = 1.0 / (SQRT_2PI * sqrt(var));
        double half_inv_var = 0.5 / var;
        for (i = 0; i < n; ++i) {
            double xi = x_data[i];
            out_data[i] = inv_norm * exp(-half_inv_var * xi * xi);
        }
    } else {
        double c_nu = exp(lgamma(0.5 * (nu + 1.0)) - lgamma(0.5 * nu)) /
                      (sqrt(nu * M_PI) * scale);
        double power = -0.5 * (nu + 1.0);
        double inv_nu_scale2 = 1.0 / (nu * scale * scale);
        for (i = 0; i < n; ++i) {
            double xi = x_data[i];
            double acc = 0.0;
            for (j = 0; j < m; ++j) {
                double d = xi - sd * z_data[j];
                acc += p_data[j] * pow(1.0 + d * d * inv_nu_scale2, power);
            }
            out_data[i] = c_nu * acc;
        }
    }
    Py_END_ALLOW_THREADS

done:
    PyBuffer_Release(&x_buf);
    PyBuffer_Release(&z_buf);
    PyBuffer_Release(&p_buf);
    return out_obj;
}

/* 3. Add the Gaussian spike to the weighted global slab at kappa * sd_ref.
 * The Python caller evaluates the slab via the Faddeeva/Voigt identity at nu=3.
 */
static PyObject *
transport_kernel_spike_slab(PyObject *self, PyObject *args)
{
    Py_buffer lag = {0}, slab = {0};
    PyObject *lag_obj, *slab_obj, *out = NULL;
    double floor_sd, pi0, coefficient;
    Py_ssize_t n, slab_n, i;
    const double *x, *s;
    double *density;

    (void)self;
    if (!PyArg_ParseTuple(args, "OOdd:transport_kernel_spike_slab",
                          &lag_obj, &slab_obj, &floor_sd, &pi0)) {
        return NULL;
    }
    if (!isfinite(floor_sd) || floor_sd <= 0.0 || !(pi0 > 0.0 && pi0 < 1.0)) {
        PyErr_SetString(PyExc_ValueError, "sd must be positive and pi0 must be in (0, 1)");
        return NULL;
    }
    if (PyObject_GetBuffer(lag_obj, &lag, DOUBLE_BUFFER_FLAGS) < 0 ||
        PyObject_GetBuffer(slab_obj, &slab, DOUBLE_BUFFER_FLAGS) < 0) {
        goto done;
    }
    if (!check_vector_any(&lag, "lags", &n) ||
        !check_vector_any(&slab, "slab", &slab_n) || n != slab_n) {
        if (PyErr_Occurred() == NULL) {
            PyErr_SetString(PyExc_ValueError, "lags and slab must have equal length");
        }
        goto done;
    }
    out = PyBytes_FromStringAndSize(NULL, n * (Py_ssize_t)sizeof(double));
    if (out == NULL) {
        goto done;
    }
    x = (const double *)lag.buf;
    s = (const double *)slab.buf;
    density = (double *)PyBytes_AS_STRING(out);
    coefficient = pi0 / (SQRT_2PI * floor_sd);

    Py_BEGIN_ALLOW_THREADS
    for (i = 0; i < n; ++i) {
        double z = x[i] / floor_sd;
        density[i] = coefficient * exp(-0.5 * z * z) + s[i];
    }
    Py_END_ALLOW_THREADS

done:
    PyBuffer_Release(&lag);
    PyBuffer_Release(&slab);
    return out;
}

/* 4. Exact Breslow two-arm Cox partial log-likelihood over vector x. */
static PyObject *
cox_partial_loglik(PyObject *self, PyObject *args)
{
    Py_buffer x_buf = {0}, l0_buf = {0}, l1_buf = {0}, d0_buf = {0}, d1_buf = {0};
    PyObject *x_obj, *l0_obj, *l1_obj, *d0_obj, *d1_obj;
    Py_ssize_t n, m, m1, m2, m3, i, j;
    PyObject *out_obj = NULL;
    const double *x_data, *l0_data, *l1_data, *d0_data, *d1_data;
    double *out_data;

    (void)self;
    if (!PyArg_ParseTuple(args, "OOOOO:cox_partial_loglik", &x_obj, &l0_obj,
                          &l1_obj, &d0_obj, &d1_obj)) {
        return NULL;
    }
    if (PyObject_GetBuffer(x_obj, &x_buf, DOUBLE_BUFFER_FLAGS) < 0 ||
        PyObject_GetBuffer(l0_obj, &l0_buf, DOUBLE_BUFFER_FLAGS) < 0 ||
        PyObject_GetBuffer(l1_obj, &l1_buf, DOUBLE_BUFFER_FLAGS) < 0 ||
        PyObject_GetBuffer(d0_obj, &d0_buf, DOUBLE_BUFFER_FLAGS) < 0 ||
        PyObject_GetBuffer(d1_obj, &d1_buf, DOUBLE_BUFFER_FLAGS) < 0) {
        goto done;
    }
    if (!check_vector_any(&x_buf, "x", &n) ||
        !check_vector_any(&l0_buf, "log0", &m) ||
        !check_vector_any(&l1_buf, "log1", &m1) ||
        !check_vector_any(&d0_buf, "d0", &m2) ||
        !check_vector_any(&d1_buf, "d1", &m3) ||
        m != m1 || m != m2 || m != m3) {
        if (PyErr_Occurred() == NULL) {
            PyErr_SetString(PyExc_ValueError,
                            "Cox risk-set arrays must have equal length");
        }
        goto done;
    }
    out_obj = PyBytes_FromStringAndSize(NULL, n * (Py_ssize_t)sizeof(double));
    if (out_obj == NULL) {
        goto done;
    }
    x_data = (const double *)x_buf.buf;
    l0_data = (const double *)l0_buf.buf;
    l1_data = (const double *)l1_buf.buf;
    d0_data = (const double *)d0_buf.buf;
    d1_data = (const double *)d1_buf.buf;
    out_data = (double *)PyBytes_AS_STRING(out_obj);

    Py_BEGIN_ALLOW_THREADS
    for (i = 0; i < n; ++i) {
        double theta = x_data[i];
        double total = 0.0;
        for (j = 0; j < m; ++j) {
            double a = logadd(l0_data[j], theta + l1_data[j]);
            double b = logadd(l0_data[j] - theta, l1_data[j]);
            total -= a * d0_data[j] + b * d1_data[j];
        }
        out_data[i] = total;
    }
    Py_END_ALLOW_THREADS

done:
    PyBuffer_Release(&x_buf);
    PyBuffer_Release(&l0_buf);
    PyBuffer_Release(&l1_buf);
    PyBuffer_Release(&d0_buf);
    PyBuffer_Release(&d1_buf);
    return out_obj;
}

/* 5. Exact Fisher-information ELIR prior ESS on a uniform 1D grid. */
static PyObject *
elir_ess_fisher(PyObject *self, PyObject *args)
{
    Py_buffer grid_buf = {0}, dens_buf = {0};
    PyObject *grid_obj, *dens_obj;
    double unit_info;
    Py_ssize_t n, n_d, i;
    const double *grid, *dens;
    double *d_norm = NULL;
    double *fi_vals = NULL;
    double *fi_x = NULL;
    double area = 0.0, max_d = 0.0, thresh, step, fisher = 0.0;
    Py_ssize_t kept = 0;
    PyObject *result = NULL;

    (void)self;
    if (!PyArg_ParseTuple(args, "OOd:elir_ess_fisher", &grid_obj, &dens_obj,
                          &unit_info)) {
        return NULL;
    }
    if (PyObject_GetBuffer(grid_obj, &grid_buf, DOUBLE_BUFFER_FLAGS) < 0 ||
        PyObject_GetBuffer(dens_obj, &dens_buf, DOUBLE_BUFFER_FLAGS) < 0) {
        goto done;
    }
    if (!check_vector_any(&grid_buf, "grid", &n) ||
        !check_vector_any(&dens_buf, "dens", &n_d) || n != n_d || n < 3) {
        if (PyErr_Occurred() == NULL) {
            PyErr_SetString(PyExc_ValueError,
                            "grid and dens must be aligned vectors of length >= 3");
        }
        goto done;
    }
    if (!(unit_info > 0.0) || !isfinite(unit_info)) {
        PyErr_SetString(PyExc_ValueError, "unit_info must be positive and finite");
        goto done;
    }

    d_norm = PyMem_Malloc((size_t)n * sizeof(double));
    fi_vals = PyMem_Malloc((size_t)n * sizeof(double));
    fi_x = PyMem_Malloc((size_t)n * sizeof(double));
    if (d_norm == NULL || fi_vals == NULL || fi_x == NULL) {
        PyErr_NoMemory();
        goto done;
    }
    grid = (const double *)grid_buf.buf;
    dens = (const double *)dens_buf.buf;

    Py_BEGIN_ALLOW_THREADS
    step = grid[1] - grid[0];
    for (i = 0; i < n; ++i) {
        d_norm[i] = dens[i] > 1e-300 ? dens[i] : 1e-300;
    }
    for (i = 0; i < n - 1; ++i) {
        area += 0.5 * (d_norm[i] + d_norm[i + 1]) * (grid[i + 1] - grid[i]);
    }
    for (i = 0; i < n; ++i) {
        d_norm[i] /= area;
        if (d_norm[i] > max_d) {
            max_d = d_norm[i];
        }
    }
    thresh = 1e-14 * max_d;
    for (i = 0; i < n; ++i) {
        double dp;
        if (i == 0) {
            dp = (d_norm[1] - d_norm[0]) / step;
        } else if (i == n - 1) {
            dp = (d_norm[n - 1] - d_norm[n - 2]) / step;
        } else {
            dp = (d_norm[i + 1] - d_norm[i - 1]) / (2.0 * step);
        }
        if (d_norm[i] > thresh) {
            fi_x[kept] = grid[i];
            fi_vals[kept] = (dp * dp) / d_norm[i];
            kept++;
        }
    }
    for (i = 0; i < kept - 1; ++i) {
        fisher += 0.5 * (fi_vals[i] + fi_vals[i + 1]) * (fi_x[i + 1] - fi_x[i]);
    }
    Py_END_ALLOW_THREADS

    result = PyFloat_FromDouble(fisher / unit_info);
done:
    PyMem_Free(d_norm);
    PyMem_Free(fi_vals);
    PyMem_Free(fi_x);
    PyBuffer_Release(&grid_buf);
    PyBuffer_Release(&dens_buf);
    return result;
}

/* 6. Batched 1D Gaussian posterior moments & 95% equal-tail intervals. */
static PyObject *
gaussian_posterior_batch(PyObject *self, PyObject *args)
{
    Py_buffer grid_buf = {0}, lp_buf = {0}, y_buf = {0};
    PyObject *grid_obj, *lp_obj, *y_obj;
    double J_cur;
    Py_ssize_t n_grid, n_lp, n_rep, r, i;
    const double *grid, *log_prior, *y_arr;
    PyObject *m_obj = NULL, *s_obj = NULL, *lo_obj = NULL, *hi_obj = NULL, *result = NULL;
    double *means, *sds, *lows, *highs;
    double *w = NULL, *cdf = NULL;

    (void)self;
    if (!PyArg_ParseTuple(args, "OOOd:gaussian_posterior_batch", &grid_obj,
                          &lp_obj, &y_obj, &J_cur)) {
        return NULL;
    }
    if (PyObject_GetBuffer(grid_obj, &grid_buf, DOUBLE_BUFFER_FLAGS) < 0 ||
        PyObject_GetBuffer(lp_obj, &lp_buf, DOUBLE_BUFFER_FLAGS) < 0 ||
        PyObject_GetBuffer(y_obj, &y_buf, DOUBLE_BUFFER_FLAGS) < 0) {
        goto done;
    }
    if (!check_vector_any(&grid_buf, "grid", &n_grid) ||
        !check_vector_any(&lp_buf, "log_prior", &n_lp) ||
        !check_vector_any(&y_buf, "y", &n_rep) ||
        n_grid != n_lp || n_grid < 2) {
        if (PyErr_Occurred() == NULL) {
            PyErr_SetString(PyExc_ValueError, "aligned grid and log_prior required");
        }
        goto done;
    }
    m_obj = PyBytes_FromStringAndSize(NULL, n_rep * (Py_ssize_t)sizeof(double));
    s_obj = PyBytes_FromStringAndSize(NULL, n_rep * (Py_ssize_t)sizeof(double));
    lo_obj = PyBytes_FromStringAndSize(NULL, n_rep * (Py_ssize_t)sizeof(double));
    hi_obj = PyBytes_FromStringAndSize(NULL, n_rep * (Py_ssize_t)sizeof(double));
    w = PyMem_Malloc((size_t)n_grid * sizeof(double));
    cdf = PyMem_Malloc((size_t)n_grid * sizeof(double));
    if (m_obj == NULL || s_obj == NULL || lo_obj == NULL || hi_obj == NULL ||
        w == NULL || cdf == NULL) {
        PyErr_NoMemory();
        goto done;
    }

    grid = (const double *)grid_buf.buf;
    log_prior = (const double *)lp_buf.buf;
    y_arr = (const double *)y_buf.buf;
    means = (double *)PyBytes_AS_STRING(m_obj);
    sds = (double *)PyBytes_AS_STRING(s_obj);
    lows = (double *)PyBytes_AS_STRING(lo_obj);
    highs = (double *)PyBytes_AS_STRING(hi_obj);

    Py_BEGIN_ALLOW_THREADS
    for (r = 0; r < n_rep; ++r) {
        double y = y_arr[r];
        double max_lp = -INFINITY;
        double norm_c = 0.0, mean = 0.0, var = 0.0;
        double q_lo = grid[0], q_hi = grid[n_grid - 1];
        int found_lo = 0, found_hi = 0;

        for (i = 0; i < n_grid; ++i) {
            double diff = y - grid[i];
            double lp = log_prior[i] - 0.5 * J_cur * diff * diff;
            w[i] = lp;
            if (lp > max_lp) {
                max_lp = lp;
            }
        }
        for (i = 0; i < n_grid; ++i) {
            w[i] = exp(w[i] - max_lp);
        }
        cdf[0] = 0.0;
        for (i = 0; i < n_grid - 1; ++i) {
            double dx = grid[i + 1] - grid[i];
            double seg = 0.5 * (w[i] + w[i + 1]) * dx;
            norm_c += seg;
            cdf[i + 1] = norm_c;
        }
        for (i = 0; i < n_grid; ++i) {
            w[i] /= norm_c;
            cdf[i] /= norm_c;
        }
        for (i = 0; i < n_grid - 1; ++i) {
            double dx = grid[i + 1] - grid[i];
            mean += 0.5 * (w[i] * grid[i] + w[i + 1] * grid[i + 1]) * dx;
        }
        for (i = 0; i < n_grid - 1; ++i) {
            double dx = grid[i + 1] - grid[i];
            double d0 = grid[i] - mean;
            double d1 = grid[i + 1] - mean;
            var += 0.5 * (w[i] * d0 * d0 + w[i + 1] * d1 * d1) * dx;
        }
        for (i = 0; i < n_grid - 1; ++i) {
            double c0 = cdf[i], c1 = cdf[i + 1];
            if (!found_lo && c1 >= 0.025) {
                double frac = (c1 > c0) ? (0.025 - c0) / (c1 - c0) : 0.0;
                q_lo = grid[i] + frac * (grid[i + 1] - grid[i]);
                found_lo = 1;
            }
            if (!found_hi && c1 >= 0.975) {
                double frac = (c1 > c0) ? (0.975 - c0) / (c1 - c0) : 0.0;
                q_hi = grid[i] + frac * (grid[i + 1] - grid[i]);
                found_hi = 1;
                break;
            }
        }
        means[r] = mean;
        sds[r] = sqrt(var > 1e-15 ? var : 1e-15);
        lows[r] = q_lo;
        highs[r] = q_hi;
    }
    Py_END_ALLOW_THREADS

    result = PyTuple_Pack(4, m_obj, s_obj, lo_obj, hi_obj);
done:
    PyMem_Free(w);
    PyMem_Free(cdf);
    Py_XDECREF(m_obj);
    Py_XDECREF(s_obj);
    Py_XDECREF(lo_obj);
    Py_XDECREF(hi_obj);
    PyBuffer_Release(&grid_buf);
    PyBuffer_Release(&lp_buf);
    PyBuffer_Release(&y_buf);
    return result;
}

/* 7. Exact two-arm P(theta_A > theta_C | y_C, y_A, H) over batch of replicates. */
static PyObject *
two_arm_superiority_batch(PyObject *self, PyObject *args)
{
    Py_buffer grid_buf = {0}, lp_buf = {0}, yc_buf = {0}, ya_buf = {0};
    PyObject *grid_obj, *lp_obj, *yc_obj, *ya_obj;
    double J_c, J_a;
    Py_ssize_t n_grid, n_lp, n_rep, n_ya, r, i;
    const double *grid, *log_prior, *yc_arr, *ya_arr;
    PyObject *out_obj = NULL;
    double *probs;
    double *w = NULL;
    double sqrt_ja;

    (void)self;
    if (!PyArg_ParseTuple(args, "OOOdOd:two_arm_superiority_batch", &grid_obj,
                          &lp_obj, &yc_obj, &J_c, &ya_obj, &J_a)) {
        return NULL;
    }
    if (PyObject_GetBuffer(grid_obj, &grid_buf, DOUBLE_BUFFER_FLAGS) < 0 ||
        PyObject_GetBuffer(lp_obj, &lp_buf, DOUBLE_BUFFER_FLAGS) < 0 ||
        PyObject_GetBuffer(yc_obj, &yc_buf, DOUBLE_BUFFER_FLAGS) < 0 ||
        PyObject_GetBuffer(ya_obj, &ya_buf, DOUBLE_BUFFER_FLAGS) < 0) {
        goto done;
    }
    if (!check_vector_any(&grid_buf, "grid", &n_grid) ||
        !check_vector_any(&lp_buf, "log_prior", &n_lp) ||
        !check_vector_any(&yc_buf, "y_c", &n_rep) ||
        !check_vector_any(&ya_buf, "y_a", &n_ya) ||
        n_grid != n_lp || n_rep != n_ya || n_grid < 2) {
        if (PyErr_Occurred() == NULL) {
            PyErr_SetString(PyExc_ValueError, "misaligned grid or replicate arrays");
        }
        goto done;
    }
    out_obj = PyBytes_FromStringAndSize(NULL, n_rep * (Py_ssize_t)sizeof(double));
    w = PyMem_Malloc((size_t)n_grid * sizeof(double));
    if (out_obj == NULL || w == NULL) {
        PyErr_NoMemory();
        goto done;
    }
    grid = (const double *)grid_buf.buf;
    log_prior = (const double *)lp_buf.buf;
    yc_arr = (const double *)yc_buf.buf;
    ya_arr = (const double *)ya_buf.buf;
    probs = (double *)PyBytes_AS_STRING(out_obj);
    sqrt_ja = sqrt(J_a);

    Py_BEGIN_ALLOW_THREADS
    for (r = 0; r < n_rep; ++r) {
        double yc = yc_arr[r];
        double ya = ya_arr[r];
        double max_lp = -INFINITY;
        double norm_c = 0.0, num = 0.0;
        for (i = 0; i < n_grid; ++i) {
            double diff = yc - grid[i];
            double lp = log_prior[i] - 0.5 * J_c * diff * diff;
            w[i] = lp;
            if (lp > max_lp) {
                max_lp = lp;
            }
        }
        for (i = 0; i < n_grid; ++i) {
            w[i] = exp(w[i] - max_lp);
        }
        for (i = 0; i < n_grid - 1; ++i) {
            double dx = grid[i + 1] - grid[i];
            double p0 = w[i] * normal_cdf(sqrt_ja * (ya - grid[i]));
            double p1 = w[i + 1] * normal_cdf(sqrt_ja * (ya - grid[i + 1]));
            norm_c += 0.5 * (w[i] + w[i + 1]) * dx;
            num += 0.5 * (p0 + p1) * dx;
        }
        probs[r] = num / norm_c;
    }
    Py_END_ALLOW_THREADS

done:
    PyMem_Free(w);
    PyBuffer_Release(&grid_buf);
    PyBuffer_Release(&lp_buf);
    PyBuffer_Release(&yc_buf);
    PyBuffer_Release(&ya_buf);
    return out_obj;
}

/* Helper for MEM marginal log-likelihood of one Gaussian cluster (centered at mu0). */
static double
mem_cluster_log_marg(double tau0, double sum_p, double sum_pdh,
                     double sum_pdh2, double sum_log_p_over_2pi)
{
    double P = tau0 + sum_p;
    double q = sum_pdh2 - (sum_pdh * sum_pdh) / P;
    if (q < 0.0) {
        q = 0.0;
    }
    return 0.5 * (log(tau0) - log(P)) + 0.5 * sum_log_p_over_2pi - 0.5 * q;
}

/* 8a. Exact 2^K MEM prior density on a 1D grid. */
static PyObject *
mem_prior_grid(PyObject *self, PyObject *args)
{
    Py_buffer h_buf = {0}, J_buf = {0}, grid_buf = {0};
    PyObject *h_obj, *J_obj, *grid_obj;
    double tau0, mu0, prior_exch;
    Py_ssize_t k, k_j, n_grid, i, m_idx;
    const double *h, *J, *grid;
    PyObject *out_obj = NULL;
    double *dens;
    double *log_ind = NULL, *log_p_2pi = NULL;
    double *log_w = NULL, *means = NULL, *vars = NULL;
    size_t n_models, mask;
    double log_pe, log_1mpe, max_lw = -INFINITY, sum_w = 0.0, area = 0.0;

    (void)self;
    if (!PyArg_ParseTuple(args, "OOdddO:mem_prior_grid", &h_obj, &J_obj,
                          &tau0, &mu0, &prior_exch, &grid_obj)) {
        return NULL;
    }
    if (PyObject_GetBuffer(h_obj, &h_buf, DOUBLE_BUFFER_FLAGS) < 0 ||
        PyObject_GetBuffer(J_obj, &J_buf, DOUBLE_BUFFER_FLAGS) < 0 ||
        PyObject_GetBuffer(grid_obj, &grid_buf, DOUBLE_BUFFER_FLAGS) < 0) {
        goto done;
    }
    if (!check_vector_any(&h_buf, "h", &k) ||
        !check_vector_any(&J_buf, "J", &k_j) ||
        !check_vector_any(&grid_buf, "grid", &n_grid) ||
        k != k_j || k < 1 || k > 20 || n_grid < 2) {
        if (PyErr_Occurred() == NULL) {
            PyErr_SetString(PyExc_ValueError,
                            "MEM requires aligned h, J with 1 <= K <= 20");
        }
        goto done;
    }
    n_models = (size_t)1 << (unsigned)k;
    out_obj = PyBytes_FromStringAndSize(NULL, n_grid * (Py_ssize_t)sizeof(double));
    log_ind = PyMem_Malloc((size_t)k * sizeof(double));
    log_p_2pi = PyMem_Malloc((size_t)k * sizeof(double));
    log_w = PyMem_Malloc(n_models * sizeof(double));
    means = PyMem_Malloc(n_models * sizeof(double));
    vars = PyMem_Malloc(n_models * sizeof(double));
    if (out_obj == NULL || log_ind == NULL || log_p_2pi == NULL ||
        log_w == NULL || means == NULL || vars == NULL) {
        PyErr_NoMemory();
        goto done;
    }

    h = (const double *)h_buf.buf;
    J = (const double *)J_buf.buf;
    grid = (const double *)grid_buf.buf;
    dens = (double *)PyBytes_AS_STRING(out_obj);
    log_pe = log(prior_exch);
    log_1mpe = log(1.0 - prior_exch);

    Py_BEGIN_ALLOW_THREADS
    for (i = 0; i < k; ++i) {
        double dh = h[i] - mu0;
        log_p_2pi[i] = log(J[i] / (2.0 * M_PI));
        log_ind[i] = mem_cluster_log_marg(tau0, J[i], J[i] * dh,
                                          J[i] * dh * dh, log_p_2pi[i]);
    }
    for (mask = 0; mask < n_models; ++mask) {
        double sp = 0.0, spdh = 0.0, spdh2 = 0.0, slogp = 0.0, out_ll = 0.0;
        Py_ssize_t n_in = 0;
        double ll, lp, P;
        for (i = 0; i < k; ++i) {
            if ((mask >> (unsigned)i) & 1U) {
                double dh = h[i] - mu0;
                sp += J[i];
                spdh += J[i] * dh;
                spdh2 += J[i] * dh * dh;
                slogp += log_p_2pi[i];
                n_in++;
            } else {
                out_ll += log_ind[i];
            }
        }
        ll = (n_in > 0 ? mem_cluster_log_marg(tau0, sp, spdh, spdh2, slogp)
                       : 0.0) + out_ll;
        lp = (double)n_in * log_pe + (double)(k - n_in) * log_1mpe;
        log_w[mask] = ll + lp;
        if (log_w[mask] > max_lw) {
            max_lw = log_w[mask];
        }
        P = tau0 + sp;
        means[mask] = mu0 + spdh / P;
        vars[mask] = 1.0 / P;
    }
    for (mask = 0; mask < n_models; ++mask) {
        log_w[mask] = exp(log_w[mask] - max_lw);
        sum_w += log_w[mask];
    }
    for (mask = 0; mask < n_models; ++mask) {
        log_w[mask] /= sum_w;
    }
    for (i = 0; i < n_grid; ++i) {
        double gx = grid[i];
        double acc = 0.0;
        for (m_idx = 0; m_idx < (Py_ssize_t)n_models; ++m_idx) {
            acc += log_w[m_idx] * normal_pdf(gx, means[m_idx], vars[m_idx]);
        }
        dens[i] = acc > 1e-300 ? acc : 1e-300;
    }
    for (i = 0; i < n_grid - 1; ++i) {
        area += 0.5 * (dens[i] + dens[i + 1]) * (grid[i + 1] - grid[i]);
    }
    for (i = 0; i < n_grid; ++i) {
        dens[i] /= area;
    }
    Py_END_ALLOW_THREADS

done:
    PyMem_Free(log_ind);
    PyMem_Free(log_p_2pi);
    PyMem_Free(log_w);
    PyMem_Free(means);
    PyMem_Free(vars);
    PyBuffer_Release(&h_buf);
    PyBuffer_Release(&J_buf);
    PyBuffer_Release(&grid_buf);
    return out_obj;
}

/* 8b. Exact 2^K MEM batched two-arm superiority P(theta_A > theta_C | y_C, y_A, H). */
static PyObject *
mem_two_arm_batch(PyObject *self, PyObject *args)
{
    Py_buffer h_buf = {0}, J_buf = {0}, yc_buf = {0}, ya_buf = {0};
    PyObject *h_obj, *J_obj, *yc_obj, *ya_obj;
    double tau0, mu0, J_c, J_a, prior_exch;
    Py_ssize_t k, k_j, n_rep, n_ya, r, i;
    const double *h, *J, *yc_arr, *ya_arr;
    PyObject *out_obj = NULL;
    double *probs;
    double *log_ind = NULL, *log_p_2pi = NULL;
    double *sub_sp = NULL, *sub_spdh = NULL, *sub_spdh2 = NULL;
    double *sub_slogp = NULL, *sub_out_ll = NULL, *sub_lp = NULL;
    double *log_w = NULL, *means = NULL, *tot_sds = NULL;
    size_t n_models, mask;
    double log_pe, log_1mpe, log_jc_2pi, inv_ja;

    (void)self;
    if (!PyArg_ParseTuple(args, "OOddOdOdd:mem_two_arm_batch", &h_obj, &J_obj,
                          &tau0, &mu0, &yc_obj, &J_c, &ya_obj, &J_a,
                          &prior_exch)) {
        return NULL;
    }
    if (PyObject_GetBuffer(h_obj, &h_buf, DOUBLE_BUFFER_FLAGS) < 0 ||
        PyObject_GetBuffer(J_obj, &J_buf, DOUBLE_BUFFER_FLAGS) < 0 ||
        PyObject_GetBuffer(yc_obj, &yc_buf, DOUBLE_BUFFER_FLAGS) < 0 ||
        PyObject_GetBuffer(ya_obj, &ya_buf, DOUBLE_BUFFER_FLAGS) < 0) {
        goto done;
    }
    if (!check_vector_any(&h_buf, "h", &k) ||
        !check_vector_any(&J_buf, "J", &k_j) ||
        !check_vector_any(&yc_buf, "y_c", &n_rep) ||
        !check_vector_any(&ya_buf, "y_a", &n_ya) ||
        k != k_j || n_rep != n_ya || k < 1 || k > 20) {
        if (PyErr_Occurred() == NULL) {
            PyErr_SetString(PyExc_ValueError, "invalid MEM batch inputs");
        }
        goto done;
    }
    n_models = (size_t)1 << (unsigned)k;
    out_obj = PyBytes_FromStringAndSize(NULL, n_rep * (Py_ssize_t)sizeof(double));
    log_ind = PyMem_Malloc((size_t)k * sizeof(double));
    log_p_2pi = PyMem_Malloc((size_t)k * sizeof(double));
    sub_sp = PyMem_Malloc(n_models * sizeof(double));
    sub_spdh = PyMem_Malloc(n_models * sizeof(double));
    sub_spdh2 = PyMem_Malloc(n_models * sizeof(double));
    sub_slogp = PyMem_Malloc(n_models * sizeof(double));
    sub_out_ll = PyMem_Malloc(n_models * sizeof(double));
    sub_lp = PyMem_Malloc(n_models * sizeof(double));
    log_w = PyMem_Malloc(n_models * sizeof(double));
    means = PyMem_Malloc(n_models * sizeof(double));
    tot_sds = PyMem_Malloc(n_models * sizeof(double));
    if (out_obj == NULL || log_ind == NULL || log_p_2pi == NULL ||
        sub_sp == NULL || sub_spdh == NULL || sub_spdh2 == NULL ||
        sub_slogp == NULL || sub_out_ll == NULL || sub_lp == NULL ||
        log_w == NULL || means == NULL || tot_sds == NULL) {
        PyErr_NoMemory();
        goto done;
    }

    h = (const double *)h_buf.buf;
    J = (const double *)J_buf.buf;
    yc_arr = (const double *)yc_buf.buf;
    ya_arr = (const double *)ya_buf.buf;
    probs = (double *)PyBytes_AS_STRING(out_obj);
    log_pe = log(prior_exch);
    log_1mpe = log(1.0 - prior_exch);
    log_jc_2pi = log(J_c / (2.0 * M_PI));
    inv_ja = 1.0 / J_a;

    Py_BEGIN_ALLOW_THREADS
    for (i = 0; i < k; ++i) {
        double dh = h[i] - mu0;
        log_p_2pi[i] = log(J[i] / (2.0 * M_PI));
        log_ind[i] = mem_cluster_log_marg(tau0, J[i], J[i] * dh,
                                          J[i] * dh * dh, log_p_2pi[i]);
    }
    /* Precompute historical subset sums once across all replicates! */
    for (mask = 0; mask < n_models; ++mask) {
        double sp = 0.0, spdh = 0.0, spdh2 = 0.0, slogp = 0.0, out_ll = 0.0;
        Py_ssize_t n_in = 0;
        for (i = 0; i < k; ++i) {
            if ((mask >> (unsigned)i) & 1U) {
                double dh = h[i] - mu0;
                sp += J[i];
                spdh += J[i] * dh;
                spdh2 += J[i] * dh * dh;
                slogp += log_p_2pi[i];
                n_in++;
            } else {
                out_ll += log_ind[i];
            }
        }
        sub_sp[mask] = sp;
        sub_spdh[mask] = spdh;
        sub_spdh2[mask] = spdh2;
        sub_slogp[mask] = slogp;
        sub_out_ll[mask] = out_ll;
        sub_lp[mask] = (double)n_in * log_pe + (double)(k - n_in) * log_1mpe;
        tot_sds[mask] = sqrt(1.0 / (tau0 + J_c + sp) + inv_ja);
    }
    for (r = 0; r < n_rep; ++r) {
        double dyc = yc_arr[r] - mu0;
        double ya = ya_arr[r];
        double max_lw = -INFINITY;
        double sum_w = 0.0, acc = 0.0;
        for (mask = 0; mask < n_models; ++mask) {
            double sp = J_c + sub_sp[mask];
            double spdh = J_c * dyc + sub_spdh[mask];
            double spdh2 = J_c * dyc * dyc + sub_spdh2[mask];
            double slogp = log_jc_2pi + sub_slogp[mask];
            double lw = mem_cluster_log_marg(tau0, sp, spdh, spdh2, slogp) +
                        sub_out_ll[mask] + sub_lp[mask];
            log_w[mask] = lw;
            if (lw > max_lw) {
                max_lw = lw;
            }
            means[mask] = mu0 + spdh / (tau0 + sp);
        }
        for (mask = 0; mask < n_models; ++mask) {
            double w = exp(log_w[mask] - max_lw);
            log_w[mask] = w;
            sum_w += w;
        }
        for (mask = 0; mask < n_models; ++mask) {
            acc += (log_w[mask] / sum_w) *
                   normal_cdf((ya - means[mask]) / tot_sds[mask]);
        }
        probs[r] = acc;
    }
    Py_END_ALLOW_THREADS

done:
    PyMem_Free(log_ind);
    PyMem_Free(log_p_2pi);
    PyMem_Free(sub_sp);
    PyMem_Free(sub_spdh);
    PyMem_Free(sub_spdh2);
    PyMem_Free(sub_slogp);
    PyMem_Free(sub_out_ll);
    PyMem_Free(sub_lp);
    PyMem_Free(log_w);
    PyMem_Free(means);
    PyMem_Free(tot_sds);
    PyBuffer_Release(&h_buf);
    PyBuffer_Release(&J_buf);
    PyBuffer_Release(&yc_buf);
    PyBuffer_Release(&ya_buf);
    return out_obj;
}

static PyMethodDef core_methods[] = {
    {"log_evidence", log_evidence, METH_VARARGS,
     "Compute log evidence and source-inclusion numerators from float64 buffers."},
    {"slab_t_convolve", slab_t_convolve, METH_VARARGS,
     "Convolve Normal(0, sd^2) with Student-t_nu(0, scale) via Gauss-Hermite quadrature."},
    {"transport_kernel_spike_slab", transport_kernel_spike_slab, METH_VARARGS,
     "Add the weighted Gaussian spike to the global slab."},
    {"cox_partial_loglik", cox_partial_loglik, METH_VARARGS,
     "Evaluate Breslow two-arm Cox partial log-likelihood over a float64 grid."},
    {"elir_ess_fisher", elir_ess_fisher, METH_VARARGS,
     "Integrate Fisher information for ELIR prior ESS on a uniform grid."},
    {"gaussian_posterior_batch", gaussian_posterior_batch, METH_VARARGS,
     "Compute batched 1D Gaussian posterior moments and 95% intervals."},
    {"two_arm_superiority_batch", two_arm_superiority_batch, METH_VARARGS,
     "Compute batched two-arm P(theta_A > theta_C | y_C, y_A, H) on a 1D prior grid."},
    {"mem_prior_grid", mem_prior_grid, METH_VARARGS,
     "Evaluate exact 2^K MEM prior density on a 1D grid."},
    {"mem_two_arm_batch", mem_two_arm_batch, METH_VARARGS,
     "Evaluate exact 2^K MEM two-arm superiority probabilities over a replicate batch."},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef core_module = {
    PyModuleDef_HEAD_INIT,
    .m_name = "_ruip_core",
    .m_doc = "C11 kernels for rUIP recursion, quadrature, and comparator priors.",
    .m_size = -1,
    .m_methods = core_methods,
};

PyMODINIT_FUNC
PyInit__ruip_core(void)
{
    return PyModule_Create(&core_module);
}
