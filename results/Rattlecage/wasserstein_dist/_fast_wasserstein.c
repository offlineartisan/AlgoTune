#define PY_SSIZE_T_CLEAN
#include <Python.h>
#define NPY_NO_DEPRECATED_API NPY_1_7_API_VERSION
#include <numpy/arrayobject.h>
#include <math.h>
#include <stddef.h>

static PyObject *fast_wasserstein(PyObject *self, PyObject *args) {
    PyObject *u_obj, *v_obj;
    if (!PyArg_ParseTuple(args, "OO", &u_obj, &v_obj)) {
        return NULL;
    }

    if (PyList_CheckExact(u_obj) && PyList_CheckExact(v_obj)) {
        Py_ssize_t n = PyList_GET_SIZE(u_obj);
        if (n != PyList_GET_SIZE(v_obj)) {
            Py_RETURN_NONE;
        }
        if (n <= 1) {
            return PyFloat_FromDouble(0.0);
        }

        PyObject **u_items = ((PyListObject *)u_obj)->ob_item;
        PyObject **v_items = ((PyListObject *)v_obj)->ob_item;

        double cu = 0.0, cv = 0.0, dist = 0.0;
        int ok = 1;
        Py_ssize_t nm1 = n - 1;
        for (Py_ssize_t i = 0; i < nm1; ++i) {
            PyObject *uo = u_items[i];
            PyObject *vo = v_items[i];
            if (!PyFloat_CheckExact(uo) || !PyFloat_CheckExact(vo)) {
                ok = 0;
                break;
            }
            double ui = PyFloat_AS_DOUBLE(uo);
            double vi = PyFloat_AS_DOUBLE(vo);
            if (ui < 0.0 || vi < 0.0) {
                Py_RETURN_NONE;
            }
            cu += ui;
            cv += vi;
            dist += fabs(cu - cv);
        }
        if (ok) {
            PyObject *uo = u_items[nm1];
            PyObject *vo = v_items[nm1];
            if (PyFloat_CheckExact(uo) && PyFloat_CheckExact(vo)) {
                double ui = PyFloat_AS_DOUBLE(uo);
                double vi = PyFloat_AS_DOUBLE(vo);
                if (ui < 0.0 || vi < 0.0) {
                    Py_RETURN_NONE;
                }
                cu += ui;
                cv += vi;
                if (cu <= 0.0 || cv <= 0.0) {
                    Py_RETURN_NONE;
                }
                if (fabs(cu - 1.0) <= 1e-11 && fabs(cv - 1.0) <= 1e-11) {
                    return PyFloat_FromDouble(dist);
                }
                double inv_u = 1.0 / cu;
                double inv_v = 1.0 / cv;
                double nu = 0.0, nv = 0.0, ndist = 0.0;
                for (Py_ssize_t i = 0; i < nm1; ++i) {
                    nu += PyFloat_AS_DOUBLE(u_items[i]);
                    nv += PyFloat_AS_DOUBLE(v_items[i]);
                    ndist += fabs(nu * inv_u - nv * inv_v);
                }
                return PyFloat_FromDouble(ndist);
            }
        }
    }

    PyArrayObject *u_arr = (PyArrayObject *)PyArray_FROM_OTF(u_obj, NPY_DOUBLE, NPY_ARRAY_C_CONTIGUOUS | NPY_ARRAY_ALIGNED);
    if (!u_arr) return NULL;
    PyArrayObject *v_arr = (PyArrayObject *)PyArray_FROM_OTF(v_obj, NPY_DOUBLE, NPY_ARRAY_C_CONTIGUOUS | NPY_ARRAY_ALIGNED);
    if (!v_arr) {
        Py_DECREF(u_arr);
        return NULL;
    }
    if (PyArray_NDIM(u_arr) != 1 || PyArray_NDIM(v_arr) != 1 ||
        PyArray_DIM(u_arr, 0) != PyArray_DIM(v_arr, 0)) {
        Py_DECREF(u_arr);
        Py_DECREF(v_arr);
        Py_RETURN_NONE;
    }
    Py_ssize_t n = PyArray_DIM(u_arr, 0);
    if (n <= 1) {
        Py_DECREF(u_arr);
        Py_DECREF(v_arr);
        return PyFloat_FromDouble(0.0);
    }
    const double *u = (const double *)PyArray_DATA(u_arr);
    const double *v = (const double *)PyArray_DATA(v_arr);
    double cu = 0.0, cv = 0.0, dist = 0.0;
    Py_ssize_t nm1 = n - 1;
    for (Py_ssize_t i = 0; i < nm1; ++i) {
        double ui = u[i], vi = v[i];
        if (ui < 0.0 || vi < 0.0) {
            Py_DECREF(u_arr);
            Py_DECREF(v_arr);
            Py_RETURN_NONE;
        }
        cu += ui;
        cv += vi;
        dist += fabs(cu - cv);
    }
    if (u[nm1] < 0.0 || v[nm1] < 0.0) {
        Py_DECREF(u_arr);
        Py_DECREF(v_arr);
        Py_RETURN_NONE;
    }
    cu += u[nm1];
    cv += v[nm1];
    if (cu <= 0.0 || cv <= 0.0) {
        Py_DECREF(u_arr);
        Py_DECREF(v_arr);
        Py_RETURN_NONE;
    }
    if (!(fabs(cu - 1.0) <= 1e-11 && fabs(cv - 1.0) <= 1e-11)) {
        double inv_u = 1.0 / cu;
        double inv_v = 1.0 / cv;
        double nu = 0.0, nv = 0.0;
        dist = 0.0;
        for (Py_ssize_t i = 0; i < nm1; ++i) {
            nu += u[i];
            nv += v[i];
            dist += fabs(nu * inv_u - nv * inv_v);
        }
    }
    Py_DECREF(u_arr);
    Py_DECREF(v_arr);
    return PyFloat_FromDouble(dist);
}

static PyMethodDef Methods[] = {
    {"wasserstein_1d", fast_wasserstein, METH_VARARGS, "Fast 1D Wasserstein distance on unit grid"},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef moduledef = {
    PyModuleDef_HEAD_INIT, "_fast_wasserstein", NULL, -1, Methods
};

PyMODINIT_FUNC PyInit__fast_wasserstein(void) {
    import_array();
    return PyModule_Create(&moduledef);
}
