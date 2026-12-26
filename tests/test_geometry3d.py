import numpy as np
import pytest
from neural_networks.geometry3d import (
    primitive_mesh, triangle_areas, sample_surface, random_rotation,
    source_cohort, cloud_cohort, descriptors, LABELS)


def test_area_weighted_barycentric_sampling():
    V=np.array([[0,0,0],[1,0,0],[0,1,0],[0,0,2],[2,0,2],[0,2,2]],float)
    F=np.array([[0,1,2],[3,4,5]])
    assert np.allclose(triangle_areas(V,F),[.5,2.])
    P,ids=sample_surface(V,F,20000,5,True)
    assert abs(np.mean(ids==1)-.8)<.015
    assert np.allclose(P[ids==0,2],0) and np.allclose(P[ids==1,2],2)
    assert (P[:,:2]>=0).all()
    assert (P[ids==0,:2].sum(axis=1)<=1+1e-12).all()
    assert (P[ids==1,:2].sum(axis=1)<=2+1e-12).all()
    assert np.allclose(P[ids==0,:2].mean(axis=0),1/3,atol=.02)
    assert np.allclose(P[ids==1,:2].mean(axis=0),2/3,atol=.02)
    assert np.array_equal(P,sample_surface(V,F,20000,5))


def test_pose_and_permutation_invariance():
    V,F=primitive_mesh("tetrahedron",3)
    P=sample_surface(V,F,100,4)
    R=random_rotation(5)
    assert np.allclose(R.T@R,np.eye(3)) and np.isclose(np.linalg.det(R),1)
    raw,a=descriptors(P)
    raw2,b=descriptors(3.2*P[::-1]@R+np.array([2,-5,3]))
    assert np.allclose(a,b,atol=1e-12)
    assert not np.allclose(raw,raw2)
    with pytest.raises(ValueError): descriptors(np.zeros((5,3)))


def test_source_split_meshes_and_reproducibility():
    train,dev,test=(source_cohort(i,2) for i in (1,2,3))
    assert not (set(train[0])&set(dev[0]) or set(train[0])&set(test[0]) or set(dev[0])&set(test[0]))
    for label in LABELS:
        V,F=primitive_mesh(label,20)
        assert (triangle_areas(V,F)>0).all()
    a=cloud_cohort(train,5,count=32);b=cloud_cohort(train,5,count=32)
    assert all(np.array_equal(x,y) for x,y in zip(a,b))
    assert a[-1].shape==(16,32,3)
    assert np.array_equal(a[0][::2],a[0][1::2])


def test_closed_primitive_outward_winding_and_positive_volume():
    for label in LABELS:
        V,F=primitive_mesh(label,13)
        tri=V[F]
        normals=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
        vectors=tri.mean(axis=1)-V.mean(axis=0)
        assert np.all(np.sum(normals*vectors,axis=1)>0),label
        volume=np.sum(np.einsum("ij,ij->i",tri[:,0],np.cross(tri[:,1],tri[:,2])))/6
        assert volume>0,label
