## Run on determined

```
environment:
  add_capabilities: null
  drop_capabilities: null
  environment_variables:
    - PATH=/opt/miniconda3/envs/gsplat/bin:/opt/miniconda3/bin:/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
    - CONDA_PREFIX=/opt/miniconda3/envs/gsplat
    - CONDA_DEFAULT_ENV=gsplat
    - CUDA_HOME=/opt/miniconda3/envs/gsplat
  force_pull_image: true
  image:
    cpu: ghcr.io/mapmindai/gaussiansplatting:sha-654fad8
    cuda: ghcr.io/mapmindai/gaussiansplatting:sha-654fad8
    rocm: ghcr.io/mapmindai/gaussiansplatting:sha-654fad8
```

```
cd /EasyGaussianSplatting
rm -f gsplat_server/proto/*_pb2*.py
source scripts/gsplat/gsplat_env.sh
bash gsplat_server/proto/build.sh
```
