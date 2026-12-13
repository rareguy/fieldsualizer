"""Python API scenario: pace, make_loop, set_speed_curve, animate, write_video, save.
Run from the project folder:  python docs/examples/api_example.py
"""
import numpy as np
import perlinfield

# A still image: render() returns a numpy array, save() writes a PNG
sk = perlinfield.create("galaxies", seed=7, size=256, quality=0.5)
print(sk.save("docs/examples/api_still.png", steps=30))

# Video with a hand-made speed curve: slow, then a fast burst, then slow again.
# curve[i] is how fast the animation moves on the way into frame i (1.0 = the normal pace)
frames = 45
sk = perlinfield.create("galaxies", seed=7, size=256, pace=0.02)    # pace= is the constructor form of --pace
curve = 0.2 + 4.0 * np.exp(-((np.arange(frames) - 22) / 6.0) ** 2)
sk.set_speed_curve(curve)
count = perlinfield.write_video(sk.animate(frames), "docs/examples/13_api_speed_curve.gif", fps=15)
print(count, "frames")
