"""Identical calibrated-clock objective with shared training moments/factorizations."""
from __future__ import annotations
import time
import numpy as np
from scipy import sparse
from scipy.linalg import eigh


class SharedMoments:
    def __init__(self,X,groups,taus):
        began=time.monotonic()
        X=sparse.csr_matrix(X,dtype=np.float64)
        groups,taus=np.asarray(groups),np.asarray(taus)
        self.ntrain,self.nfeatures=X.shape
        self.groupvalues=np.unique(groups);self.ngroups=len(self.groupvalues)
        masks=[groups==j for j in self.groupvalues]
        self.full_means=np.vstack([np.asarray(X[m].mean(axis=0)).ravel() for m in masks])
        second=np.vstack([np.asarray(X[m].power(2).mean(axis=0)).ravel() for m in masks])
        variance=np.maximum(np.mean(second-self.full_means**2,axis=0),0.)
        self.active=np.flatnonzero(variance>1e-16)
        self.lookup=np.full(self.nfeatures,-1,dtype=int);self.lookup[self.active]=np.arange(len(self.active))
        self.scale=np.sqrt(variance[self.active])
        self.means=self.full_means[:,self.active]/self.scale
        self.targets=np.array([taus[m][0] for m in masks])
        self.D=self.means[1:]-self.means[0]
        self.dtarget=self.targets[1:]-self.targets[0]
        Z=X[:,self.active].toarray();Z/=self.scale
        self.density=X[:,self.active].nnz/(self.ntrain*len(self.active))
        for j,mask in enumerate(masks):
            Z[mask]-=self.means[j]
            Z[mask]*=np.sqrt(1/(self.ngroups*np.count_nonzero(mask)))
        self.covariance=Z.T@Z
        self.covariance=(self.covariance+self.covariance.T)/2
        del Z,X
        self.prepare_seconds=time.monotonic()-began

    def coordinates(self,columns):
        columns=np.asarray(columns,dtype=int)
        active_in_model=np.flatnonzero(self.lookup[columns]>=0)
        global_active=self.lookup[columns[active_in_model]]
        return columns,active_in_model,global_active


def finish(moments,columns,model_active,global_active,invD,ridge,residual,solver,prepare_seconds,solve_started):
    D=moments.D[:,global_active]
    S=D@invD
    eigenvalues,V=eigh((S+S.T)/2)
    tolerance=max(eigenvalues.max()*1e-11,1e-14)
    keep=eigenvalues>tolerance
    eta=np.linalg.solve(S,moments.dtarget) if keep.all() else np.linalg.pinv(S,rcond=1e-11)@moments.dtarget
    beta=invD@eta
    intercept=float(moments.targets[0]-moments.means[0,global_active]@beta)
    coef=np.zeros(len(columns));coef[model_active]=beta/moments.scale[global_active]
    actual=intercept+moments.full_means[:,columns]@coef
    constraint_error=float(np.max(np.abs(actual-moments.targets)))
    max_residual=float(np.max(residual))
    diagnostics={'cg_relative_residual_max':max_residual,'linear_system_relative_residual_max':max_residual,
                 'cg_info':[],'constraint_rank':int(keep.sum()),'constraint_eigenvalues':eigenvalues.tolist(),
                 'constraint_max_abs_error':constraint_error,'nfeatures_total':len(columns),
                 'nfeatures_active':len(global_active),'ridge':float(ridge),'ntrain':moments.ntrain,
                 'solver':solver,'prepared_covariance_method':'shared_dense_centered_blas',
                 'prepared_feature_density':float(moments.density),'prepare_seconds':prepare_seconds,
                 'solve_seconds':time.monotonic()-solve_started}
    if max_residual>5e-6:raise RuntimeError(f'Linear residual too large: {max_residual}')
    if constraint_error>1e-6:raise RuntimeError(f'Calibration constraint not met: {constraint_error}')
    return coef,intercept,diagnostics


class SharedCountFactor:
    """Reuse the count factor and exact Schur complements for small added blocks."""
    def __init__(self,moments,count_columns,extra_columns):
        began=time.monotonic();self.m=moments
        self.count_columns,self.count_model_active,self.base=moments.coordinates(count_columns)
        self.extra_columns=np.asarray(extra_columns,dtype=int)
        self.extra_columns=self.extra_columns[moments.lookup[self.extra_columns]>=0]
        self.extra=moments.lookup[self.extra_columns]
        self.extra_lookup={int(col):i for i,col in enumerate(self.extra_columns)}
        C=moments.covariance
        self.A=C[np.ix_(self.base,self.base)]
        self.B=C[np.ix_(self.base,self.extra)]
        self.E=C[np.ix_(self.extra,self.extra)]
        self.Db=moments.D[:,self.base]
        self.De=moments.D[:,self.extra]
        self.values,self.vectors=eigh(np.array(self.A,order='F'),driver='evd',check_finite=False,overwrite_a=True)
        if self.values[0]<-1e-7:raise RuntimeError('Count covariance is not PSD')
        self.rhs=np.column_stack((self.Db.T,self.B))
        self.projected=self.vectors.T@self.rhs
        self.current_ridge=None
        self.prepare_seconds=time.monotonic()-began

    def prepare_ridge(self,ridge):
        ridge=float(ridge)
        if ridge==self.current_ridge:return
        denominator=self.values+ridge
        if ridge<=0 or np.any(denominator<=0):raise RuntimeError('Regularized count covariance not positive definite')
        inverse=self.vectors@(self.projected/denominator[:,None])
        nconstraint=self.Db.shape[0]
        self.invDb=inverse[:,:nconstraint]
        self.invB=inverse[:,nconstraint:]
        # This checks the full shared inverse action once, rather than repeating
        # an O(p^2) residual multiplication for every small feature subset.
        errors=self.A@inverse+ridge*inverse-self.rhs
        self.errDb=errors[:,:nconstraint];self.errB=errors[:,nconstraint:]
        self.current_ridge=ridge

    def solve(self,columns,ridge):
        began=time.monotonic();self.prepare_ridge(ridge)
        columns,model_active,global_active=self.m.coordinates(columns)
        # All original count columns appear first, including inactive columns.
        if not np.array_equal(columns[:len(self.count_columns)],self.count_columns):
            raise ValueError('Every compact model must retain the complete original count basis')
        selected=[self.extra_lookup[int(c)] for c in columns[len(self.count_columns):] if self.m.lookup[c]>=0]
        ids=np.asarray(selected,dtype=int)
        if len(ids):
            B=self.B[:,ids];invB=self.invB[:,ids]
            E=self.E[np.ix_(ids,ids)]
            De=self.De[:,ids]
            schur=E+float(ridge)*np.eye(len(ids))-B.T@invB
            schur=(schur+schur.T)/2
            extra_inverse=np.linalg.solve(schur,De.T-B.T@self.invDb)
            base_inverse=self.invDb-invB@extra_inverse
            invD=np.vstack((base_inverse,extra_inverse))
            base_error=self.errDb-self.errB[:,ids]@extra_inverse
            extra_error=B.T@base_inverse+(E+float(ridge)*np.eye(len(ids)))@extra_inverse-De.T
            errors=np.vstack((base_error,extra_error))
        else:
            invD=self.invDb;errors=self.errDb
        residual=np.linalg.norm(errors,axis=0)/np.maximum(np.linalg.norm(self.m.D[:,global_active].T,axis=0),1e-30)
        return finish(self.m,columns,model_active,global_active,invD,ridge,residual,
                      'shared_count_eigh_exact_schur',self.prepare_seconds,began)


class SubsetFactor:
    """A larger subset reuses moments, with its own original-style eigensolve."""
    def __init__(self,moments,columns):
        began=time.monotonic();self.m=moments
        self.columns,self.model_active,self.global_active=moments.coordinates(columns)
        self.C=moments.covariance[np.ix_(self.global_active,self.global_active)]
        self.D=moments.D[:,self.global_active]
        self.values,self.vectors=eigh(np.array(self.C,order='F'),driver='evd',check_finite=False,overwrite_a=True)
        if self.values[0]<-1e-7:raise RuntimeError('Subset covariance is not PSD')
        self.projected=self.vectors.T@self.D.T
        self.prepare_seconds=time.monotonic()-began
    def solve(self,ridge):
        began=time.monotonic();denominator=self.values+float(ridge)
        if ridge<=0 or np.any(denominator<=0):raise RuntimeError('Regularized subset covariance not positive definite')
        invD=self.vectors@(self.projected/denominator[:,None])
        errors=self.C@invD+float(ridge)*invD-self.D.T
        residual=np.linalg.norm(errors,axis=0)/np.maximum(np.linalg.norm(self.D.T,axis=0),1e-30)
        return finish(self.m,self.columns,self.model_active,self.global_active,invD,ridge,residual,
                      'shared_moments_subset_eigh',self.prepare_seconds,began)
