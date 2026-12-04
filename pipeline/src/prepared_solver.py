#!/usr/bin/env python3
"""Reuse the same calibrated-clock quadratic problem across ridge penalties.

This module changes the linear algebra only. The objective remains the
equal-duration-weight mean within-group variance plus the same standardized
coefficient ridge, subject to the same empirical mean-calibration constraints.
For at most 6000 active features, one covariance eigendecomposition serves all
penalties. Larger problems use the original matrix-free CG tolerances.
"""
from __future__ import annotations

import time

import numpy as np
from scipy import sparse
from scipy.linalg import eigh
from scipy.sparse.linalg import LinearOperator, cg


class PreparedClockProblem:
    """Prepare a training design once and call ``solve(ridge)`` repeatedly.

    ``solve`` returns ``(coef, intercept, diagnostics)``. Coefficients are in the
    original input-feature coordinates, exactly as for CalibratedClock.
    """

    def __init__(self, X, groups, taus, dense_limit=6000):
        began = time.monotonic()
        X = sparse.csr_matrix(X, dtype=np.float64)
        groups, taus = np.asarray(groups), np.asarray(taus)
        if len(groups) != X.shape[0] or len(taus) != X.shape[0]:
            raise ValueError('X, groups, and taus must contain the same number of rows')
        self.ntrain, self.nfeatures = X.shape
        self.groupvalues, self.group_inverse = np.unique(groups, return_inverse=True)
        self.ngroups = len(self.groupvalues)
        if self.ngroups < 2:
            raise ValueError('At least two calibration durations are required')
        group_masks = [groups == j for j in self.groupvalues]
        self.full_means = np.vstack([np.asarray(X[mask].mean(axis=0)).ravel()
                                     for mask in group_masks])
        second = np.vstack([np.asarray(X[mask].power(2).mean(axis=0)).ravel()
                            for mask in group_masks])
        var = np.maximum(np.mean(second-self.full_means**2, axis=0), 0.)
        self.active = np.flatnonzero(var > 1e-16)
        if not len(self.active):
            raise ValueError('No features have positive within-duration variance')
        self.scale = np.sqrt(var[self.active])
        self.Z = X[:, self.active].multiply(1/self.scale).tocsr()
        self.means = self.full_means[:, self.active]/self.scale
        self.weights = np.empty(self.ntrain)
        for mask in group_masks:
            self.weights[mask] = 1/(self.ngroups*np.count_nonzero(mask))
        self.targets = np.array([taus[mask][0] for mask in group_masks])
        self.D = self.means[1:]-self.means[0]
        self.dtarget = self.targets[1:]-self.targets[0]
        self.density = self.Z.nnz/(self.Z.shape[0]*self.Z.shape[1])
        self.mode = 'eigh' if len(self.active) <= dense_limit else 'cg'
        self.covariance_method = 'matrix_free'
        self.eigenvalues = self.eigenvectors = self.projected_D = None

        if self.mode == 'eigh':
            # A sparse Gram matrix is useful only for genuinely sparse designs;
            # nonlinear feature blocks usually make dense BLAS substantially faster.
            if self.density < .1:
                weighted_Z = self.Z.multiply(self.weights[:, None])
                covariance = (self.Z.T@weighted_Z).toarray()
                covariance -= self.means.T@self.means/self.ngroups
                self.covariance_method = 'sparse_weighted_gram'
            else:
                dense_Z = self.Z.toarray()
                # Center before multiplying to avoid cancellation between large
                # raw second moments and squared group means. This is the same
                # within-duration covariance as the matrix-free expression.
                for j, mask in enumerate(group_masks):
                    dense_Z[mask] -= self.means[j]
                dense_Z *= np.sqrt(self.weights)[:, None]
                covariance = dense_Z.T@dense_Z
                del dense_Z
                self.covariance_method = 'dense_centered_blas'
            covariance = (covariance+covariance.T)/2
            self.eigenvalues, self.eigenvectors = eigh(covariance, driver='evd',
                                                      check_finite=False, overwrite_a=True)
            self.projected_D = self.eigenvectors.T@self.D.T
            # Retain the eigenvalues, including numerical roundoff near zero;
            # there is no truncation or altered regularization of the covariance.
            if self.eigenvalues[0] < -1e-7:
                raise RuntimeError(f'Prepared covariance is not PSD: {self.eigenvalues[0]}')
            del covariance
        self.prepare_seconds = time.monotonic()-began

    def _covariance_action(self, value):
        value = np.asarray(value)
        if value.ndim == 1:
            return (np.asarray(self.Z.T@(self.weights*(self.Z@value))).ravel()
                    - self.means.T@(self.means@value)/self.ngroups)
        return (np.asarray(self.Z.T@(self.weights[:, None]*(self.Z@value)))
                - self.means.T@(self.means@value)/self.ngroups)

    def solve(self, ridge):
        began = time.monotonic()
        ridge = float(ridge)
        if ridge <= 0:
            raise ValueError('Ridge must be positive')
        if self.mode == 'eigh':
            denominator = self.eigenvalues+ridge
            if np.any(denominator <= 0):
                raise RuntimeError('Regularized covariance is not positive definite')
            invD = self.eigenvectors@(self.projected_D/denominator[:, None])
            residual_matrix = self._covariance_action(invD)+ridge*invD-self.D.T
            residual = np.linalg.norm(residual_matrix, axis=0)/np.maximum(
                np.linalg.norm(self.D.T, axis=0), 1e-30)
            cg_info = []
        else:
            def matvec(value):
                return self._covariance_action(value)+ridge*value
            H = LinearOperator((len(self.active), len(self.active)),
                               matvec=matvec, dtype=np.float64)
            solutions, residual, cg_info = [], [], []
            for rhs in self.D:
                solution, info = cg(H, rhs, rtol=1e-6, atol=1e-10, maxiter=1800)
                error = np.linalg.norm(matvec(solution)-rhs)/max(np.linalg.norm(rhs), 1e-30)
                if info < 0 or error > 5e-6:
                    raise RuntimeError(f'CG did not converge: info={info}, residual={error}')
                solutions.append(solution)
                residual.append(error)
                cg_info.append(int(info))
            invD = np.column_stack(solutions)
            residual = np.asarray(residual)
        if np.max(residual) > 5e-6:
            raise RuntimeError(f'Prepared solve residual too large: {np.max(residual)}')
        S = self.D@invD
        eigenvalues, V = eigh((S+S.T)/2)
        tolerance = max(eigenvalues.max()*1e-11, 1e-14)
        keep = eigenvalues > tolerance
        eta = np.linalg.solve(S,self.dtarget) if keep.all() else np.linalg.pinv(S,rcond=1e-11)@self.dtarget
        beta = invD@eta
        intercept = float(self.targets[0]-self.means[0]@beta)
        coef = np.zeros(self.nfeatures)
        coef[self.active] = beta/self.scale
        actual = intercept+self.full_means@coef
        constraint_error = float(np.max(np.abs(actual-self.targets)))
        diagnostics = {
            # Compatibility field: for eigh, this is the same checked linear
            # system residual, rather than a claim that CG was used.
            'cg_relative_residual_max':float(np.max(residual)),
            'linear_system_relative_residual_max':float(np.max(residual)),
            'cg_info':cg_info, 'constraint_rank':int(keep.sum()),
            'constraint_eigenvalues':eigenvalues.tolist(),
            'constraint_max_abs_error':constraint_error,
            'nfeatures_total':self.nfeatures, 'nfeatures_active':len(self.active),
            'ridge':ridge, 'ntrain':self.ntrain, 'solver':self.mode,
            'prepared_covariance_method':self.covariance_method,
            'prepared_feature_density':float(self.density),
            'prepare_seconds':float(self.prepare_seconds),
            'solve_seconds':float(time.monotonic()-began),
        }
        if constraint_error > 1e-6:
            raise RuntimeError(f'Calibration constraints not met: {diagnostics}')
        return coef, intercept, diagnostics
