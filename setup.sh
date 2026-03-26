#!/bin/bash

module load gcc/10 python/3.10 openmpi/4.1.6
export PATH=$(pwd)/osu-install/libexec/osu-micro-benchmarks/mpi/pt2pt:$PATH