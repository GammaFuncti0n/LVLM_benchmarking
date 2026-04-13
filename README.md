```bash
docker build --build-arg UID=$(id -u) --build-arg GID=$(id -g) -t llmasajudge .
```

```bash
docker run --init -it --name llmasajudge_container --memory=32g --memory-swap=32g --shm-size=32g --cpuset-cpus=0-39 --gpus '"device=0,1,3,4,5,6"' -v $(pwd):/workspace llmasajudge
```