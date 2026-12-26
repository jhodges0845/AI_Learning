"""Original primitive triangle meshes, surface point sampling and invariant descriptors."""

import numpy as np

LABELS=("box","elongated box","tetrahedron","octahedron")


def primitive_mesh(label,seed):
    """Return vertices (xyz) and triangle indices; independently vary source dimensions."""
    rng=np.random.default_rng(seed)
    if label in LABELS[:2]:
        V=np.array([[-1,-1,-1],[1,-1,-1],[1,1,-1],[-1,1,-1],
                    [-1,-1,1],[1,-1,1],[1,1,1],[-1,1,1]],dtype=float)
        F=np.array([[0,2,1],[0,3,2],[4,5,6],[4,6,7],
                    [0,1,5],[0,5,4],[3,7,6],[3,6,2],
                    [0,4,7],[0,7,3],[1,2,6],[1,6,5]])
        scale=rng.uniform(.85,1.15,3)
        if label==LABELS[1]: scale[0]*=rng.uniform(2.2,3.)
    elif label=="tetrahedron":
        V=np.array([[1,1,1],[1,-1,-1],[-1,1,-1],[-1,-1,1]],dtype=float)
        F=np.array([[0,2,1],[0,1,3],[0,3,2],[1,2,3]])
        scale=rng.uniform(.85,1.15,3)
    elif label=="octahedron":
        V=np.array([[1,0,0],[-1,0,0],[0,1,0],[0,-1,0],[0,0,1],[0,0,-1]],dtype=float)
        F=np.array([[0,2,4],[2,1,4],[1,3,4],[3,0,4],
                    [2,0,5],[1,2,5],[3,1,5],[0,3,5]])
        scale=rng.uniform(.85,1.15,3)
    else:
        raise ValueError("Unknown primitive.")
    return V*scale,F


def triangle_areas(V,F):
    V,F=np.asarray(V,dtype=float),np.asarray(F)
    if (V.ndim!=2 or V.shape[1]!=3 or not np.isfinite(V).all()
            or F.ndim!=2 or F.shape[1]!=3 or not len(F)
            or not np.issubdtype(F.dtype,np.integer) or (F<0).any() or (F>=len(V)).any()):
        raise ValueError("Require finite 3D vertices and valid triangular index array.")
    triangles=V[F]
    return .5*np.linalg.norm(np.cross(triangles[:,1]-triangles[:,0],triangles[:,2]-triangles[:,0]),axis=1)


def sample_surface(V,F,count,seed,return_faces=False):
    """Sample triangle proportional to area, then uniform barycentric location."""
    V,F=np.asarray(V,dtype=float),np.asarray(F)
    areas=triangle_areas(V,F)
    if count<1 or areas.sum()<=0:
        raise ValueError("Positive count and nonzero total area required.")
    rng=np.random.default_rng(seed)
    ids=rng.choice(len(F),size=count,p=areas/areas.sum())
    u=np.sqrt(rng.random(count));v=rng.random(count)
    weights=np.column_stack([1-u,u*(1-v),u*v])
    points=np.sum(V[F[ids]]*weights[:,:,None],axis=1)
    return (points,ids) if return_faces else points


def random_rotation(seed):
    """QR produces a random orthogonal proper rotation; row-vector P @ R."""
    rng=np.random.default_rng(seed)
    Q,R=np.linalg.qr(rng.normal(size=(3,3)))
    Q=Q*np.sign(np.diag(R))[None,:]
    if np.linalg.det(Q)<0: Q[:,0]*=-1
    return Q


def pose_cloud(points,seed,difficult=False):
    rng=np.random.default_rng(seed)
    R=random_rotation(int(rng.integers(0,2**62)))
    scale=rng.uniform(.35,3.) if difficult else rng.uniform(.8,1.3)
    translation=rng.uniform(-5,5,3) if difficult else rng.uniform(-.8,.8,3)
    noisy=points@R*scale+translation
    # Noise amplitude relative to object scale; no anisotropic transform at pose stage.
    noisy+=scale*rng.normal(0,.035 if difficult else .006,size=noisy.shape)
    return noisy[rng.permutation(len(noisy))]


def source_cohort(seed,per_class):
    """Generate independent whole source IDs prior to point sampling or poses."""
    if per_class<1: raise ValueError("Require nonempty cohort.")
    rng=np.random.default_rng(seed)
    ids=[];labels=[]
    for label in LABELS:
        for _ in range(per_class):
            ids.append(int(rng.integers(0,2**62)));labels.append(label)
    if len(set(ids))!=len(ids): raise RuntimeError("Source ID collision.")
    order=rng.permutation(len(ids))
    return np.asarray(ids)[order],np.asarray(labels)[order]


def descriptors(points):
    """Axis-dependent baseline and permutation/rigid/uniform-scale invariant features."""
    P=np.asarray(points,dtype=float)
    if P.ndim!=2 or P.shape[1]!=3 or len(P)<3 or not np.isfinite(P).all():
        raise ValueError("Require finite cloud with at least three xyz points.")
    # Raw summary deliberately keeps world-axis/scale effects.
    raw=np.r_[P.mean(axis=0),P.std(axis=0),np.ptp(P,axis=0)]
    Y=P-P.mean(axis=0)
    scale=np.sqrt(np.mean(np.sum(Y*Y,axis=1)))
    if scale<=1e-12: raise ValueError("Cloud has zero spread.")
    Y=Y/scale
    covariance=Y.T@Y/len(Y)
    eigen=np.linalg.eigvalsh(covariance)
    radii=np.linalg.norm(Y,axis=1)
    d=np.linalg.norm(Y[:,None,:]-Y[None,:,:],axis=-1)
    pairs=d[np.triu_indices(len(Y),1)]
    q=[.05,.10,.25,.50,.75,.90,.95]
    # Local neighbor spacings, also invariant to point order and rigid pose.
    np.fill_diagonal(d,np.inf)
    nearest=d.min(axis=1)
    invariant=np.r_[eigen,np.quantile(radii,q),np.quantile(pairs,q),
                    np.mean(radii**3),np.mean(radii**4),np.quantile(nearest,[.1,.5,.9])]
    return raw,invariant


def cloud_cohort(sources,sampling_seed,poses=2,difficult=False,count=192):
    """Independently sample and pose each source; one ID per whole source mesh."""
    rng=np.random.default_rng(sampling_seed)
    ids,labels=sources
    if len(ids)!=len(labels) or len(set(ids))!=len(ids) or poses<1:
        raise ValueError("Require unique aligned sources and positive pose count.")
    raw=[]; invariant=[]; clouds=[]
    for key,label in zip(ids,labels):
        V,F=primitive_mesh(label,int(key))
        for _ in range(poses):
            P=sample_surface(V,F,count,int(rng.integers(0,2**62)))
            P=pose_cloud(P,int(rng.integers(0,2**62)),difficult)
            a,b=descriptors(P)
            raw.append(a);invariant.append(b);clouds.append(P)
    return np.repeat(ids,poses),np.repeat(labels,poses),np.asarray(raw),np.asarray(invariant),np.asarray(clouds)
