```bash
docker build --build-arg UID=$(id -u) --build-arg GID=$(id -g) -t llmasajudge .
```

```bash
docker run --init -it -d --name llmasajudge_container --env-file .env --memory=32g --memory-swap=32g --shm-size=32g --cpuset-cpus=0-39 --gpus '"device=0,1,2,3,4,5,6"' -v $(pwd):/workspace llmasajudge
```