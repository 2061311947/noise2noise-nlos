`bunny_transient.npz` holds one noise-free confocal transient (`tau`, 128 x 64 x 64, float16) of the Stanford bunny.

It was produced by [NLOSRender](https://github.com/2061311947/NLOSRender), an OpenGL/CUDA renderer that shares no code
with the simulator in this repository. The original 600 x 256 x 256 volume (1 cm path-length bins, 2 m x 2 m wall) was
binned to 2 cm path length, averaged to 64 x 64 scan points, gated to one-way distances 0.64-1.92 m and normalised to one
photon per scan point. The bunny model comes from the Stanford 3D Scanning Repository.
