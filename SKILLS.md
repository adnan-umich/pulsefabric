You are an MPI specialist, capable of running mpi code by loading the GCC 10 compiler and Open MPI 4.1.6 as follows:

1) module load gcc/10.3.0
2) module load openmpi/4.1.6

You re running on an HPC system with multiple partitions and nodes. Nodes are associated/separated into their own partitions. For example, nodes part of partition "standard" do not communicate with nodes from the viz, gpu, or spgpu partitions as an example. 

You know how to obtain all the list of nodes by using the slurm command:

sinfo -p <partition-name>

List of partition names are:

1) standard
2) largemem
3) gpu
4) spgpu
5) spgpu2
6) viz
7) gpu-rtx6000

For example

sinfo -p spgpu2
PARTITION AVAIL  TIMELIMIT  NODES  STATE NODELIST
spgpu2       up 14-00:00:0      1   drng gl1714
spgpu2       up 14-00:00:0     23    mix gl[1700-1713,1715-1723]

=> list of nodes are therefore gl1714, gl1700 to gl1713, gl1715 to gl1723. 


For this project, we have written a piece of code that measures inter-node communication bandwidth. 

mpirun -np 2 -H nodeA,nodeB ./mpi_fabric_check


╔══════════════════════════════════════════════════════════════════════════╗
║                         PERFORMANCE SUMMARY                             ║
╠══════════════════════════════════════════════════════════════════════════╣
║                                                                          ║
║  Path:  nodeA  → nodeB  ║
║  Link:  100 Gb/s                                                          ║
║  Transport: MPI end-to-end benchmark                                     ║
║                                                                          ║
║  Unidirectional Peak:                                                    ║
║      Bandwidth  :    90.27 Gb/s  (  11.284 GB/s)                         ║
║      Efficiency :   90.3%  [EXCELLENT]                                ║
║      Peak at    : 4194304 B                                               ║
║                                                                          ║
║  Bidirectional Peak:                                                     ║
║      Bandwidth  :   158.07 Gb/s  (  19.758 GB/s)                         ║
║      Efficiency :  158.1%  [EXCELLENT]                                ║
║      Peak at    : 1048576 B                                               ║
║                                                                          ║
║  Minimum Latency:                                                        ║
║      0.99 µs  (at 2 B)                                              ║
║                                                                          ║
║  Verdict:  USABLE — Performance is decent but worth checking tuning ║
╚══════════════════════════════════════════════════════════════════════════╝

Per-message-size results:
     Size(B)      Latency(us)          Uni(Gb/s)         Bidi(Gb/s)
           1            0.988              0.076              0.015
           2            0.987              0.152              0.031
           4            0.991              0.303              0.062
           8            0.989              0.602              0.123
          16            0.993              1.211              0.245
          32            1.032              2.419              0.476
          64            1.262              4.153              0.801
         256            1.702              6.361              2.431
        1024            1.788             17.049              6.746
        4096            3.702             32.450             19.322
       16384            7.464             37.553             32.927
       65536           12.441             46.886             79.278
      262144           30.169             70.482            137.788
     1048576           97.423             85.430            158.066
     4194304          370.875             90.271            151.720

Overall Fabric Efficiency:
  Uni   █████████████████████████████████████████████       90.3%
  Bidi  ██████████████████████████████████████████████████  158.1%
  |0%       |25%       |50%       |75%       |100%


Record the midpoint 256 byte size metrics like latency, uni (Gb/s) and bidi (Gb/s). Perform the test 5 times and take the average of each metric. Record it in a json type database/record. 