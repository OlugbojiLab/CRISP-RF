# Running CRISP-RF with Docker

The image contains Python 3.11, the `crisp-rf` package with the `examples`,
`fetch` and `test` extras, JupyterLab, and the example notebooks and tests.
You do not need Python, Jupyter or ObsPy on your own machine, only Docker.

## Install Docker

- macOS and Windows: install Docker Desktop from https://www.docker.com/products/docker-desktop/
  and start it. On macOS you can use Colima instead; see the memory note below.
- Linux: install Docker Engine and add your account to the `docker` group, then
  log out and in again.

Check that it works:

```bash
docker run --rm hello-world
```

## Give Docker enough memory

The notebooks run one solver per processor core, and each needs up to 1.7 GB of
memory: about 8 GB with four cores. The usual settings give Docker less,
and then a notebook stops with `Kernel died` or `BrokenProcessPool`.

- Docker Desktop: Settings, Resources, set Memory to 8 GB or more.
- Colima starts with 2 GB. Start it with more:

```bash
colima stop
colima start --cpu 4 --memory 8
```

- Linux: Docker uses the memory of the computer; nothing to set.

## Build the image once

Run this from the top of the repository, the folder that contains the
`Dockerfile`:

```bash
docker build -t crisprf-v01 .
```

The build takes several minutes the first time. It has been tested on
Intel and AMD computers (amd64). On Apple silicon and arm64 Linux it compiles
ObsPy, so it takes longer. It downloads the dependencies pinned in
`constraints.txt`. Nothing is pushed to a registry.

To check what is inside:

```bash
docker run --rm crisprf-v01 python -c "import sys, numpy, scipy, crisprf; print(sys.version); print('numpy', numpy.__version__); print('scipy', scipy.__version__); print('crisprf', crisprf.__version__)"
```

## Use 1: open the notebooks

```bash
docker run --rm -p 127.0.0.1:8888:8888 --name crisprf-v01-jupyter crisprf-v01
```

Open the URL that the terminal prints, for example
`http://127.0.0.1:8888/lab?token=...`. The notebooks are in the file browser
on the left. The server listens on `127.0.0.1` only, so it is not reachable
from other machines, and it keeps its access token. Copy the whole URL with
the token. If you started the container in the background, read the URL with:

```bash
docker logs crisprf-v01-jupyter
```

Never start Jupyter with an empty token or `--allow-root`.

## Use 2: run the tests

```bash
docker run --rm --network none --name crisprf-v01-test crisprf-v01 python -m pytest -q -p no:cacheprovider /opt/crisprf/tests
```

`--network none` proves that the offline tests need no network. Tests that
call a public FDSN service are skipped unless you set `CRISPRF_NETWORK=1`.

## Use 3: run a script on your own data

Put your script and data in one folder and run Docker from that folder. The
folder appears as `/data` inside the container:

```bash
docker run --rm -it -v "$PWD:/data" -w /data --name crisprf-v01-script crisprf-v01 python my_script.py
```

On Windows PowerShell use `-v "${PWD}:/data"`. Replace `my_script.py` with
your script and its arguments. Files written to `/data` appear in your folder.
Keep the quotes around the path if it contains spaces.

## Stop and clean up

- Foreground container: press `Ctrl+C`.
- Background container: `docker stop crisprf-v01-jupyter`.
- Remove a stopped container: `docker rm crisprf-v01-jupyter`.
- Remove the image when you no longer need it: `docker rmi crisprf-v01`.

Containers started with `--rm` delete themselves when they stop.

## Common errors

**`Cannot connect to the Docker daemon`**
Docker is not running. Start Docker Desktop, or run
`colima start --cpu 4 --memory 8`, then try again.

**`Kernel died`, `BrokenProcessPool` or `Killed`**
Docker ran out of memory. Give it more, as described above.

**`Bind for 127.0.0.1:8888 failed: port is already allocated`**
Another program uses port 8888. Publish a different host port, for example
`-p 127.0.0.1:8889:8888`, and open `http://127.0.0.1:8889/lab?token=...`.

**`The container name "/crisprf-v01-jupyter" is already in use`**
An old container still exists. Remove it with
`docker rm crisprf-v01-jupyter`, or use another `--name`.

**Jupyter asks for a token or password**
Copy the URL from the terminal or from `docker logs crisprf-v01-jupyter`.
The token is generated at start. Do not disable it.

**`exec format error` or `no matching manifest`**
The image was built for a different CPU architecture. Build it on the machine
that will run it, or with Buildx for both platforms:

```bash
docker buildx build --platform linux/amd64,linux/arm64 -t crisprf-v01 .
```

**`ModuleNotFoundError: No module named 'crisprf'`**
The command ran on the host instead of in the container. Put `crisprf-v01`
and the command after `docker run`.

**Permission denied on a mounted folder (Linux)**
The container runs as user `crisprf` with user id 1000. Give that id read and
write access to the folder, or run with `--user "$(id -u):$(id -g)"`.

**Notebook cannot find `data/...`**
Run the notebook from the `examples` folder. The default working directory of
the image is `/opt/crisprf/examples`, so the relative `data/` paths resolve.
