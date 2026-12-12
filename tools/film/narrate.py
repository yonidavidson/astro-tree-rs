"""Generate the original narration offline with Kokoro ONNX model-files-v1.0."""
import os
from pathlib import Path
import soundfile as sf
from kokoro_onnx import Kokoro

lines = [
"Where does one cloud of gas end, and another begin?",
"In this radio observation, bright peaks look like separate islands.",
"Lower the threshold, and they connect.",
"Astronomers trace those connections to study how gas gathers in regions where stars form.",
"Are these two clumps moving together? Radio waves tell us how fast gas moves along our line of sight.",
"Here, their speeds differ by about six hundred and fifty meters per second. That helps us study motion inside a stellar nursery.",
"We used AI to port the tree building algorithm to Rust.",
"Researchers still work in Python.",
"We tested it on ten million measurements of hydrogen. From reading the data, to finding the centers, to saving the tree.",
"Astro dendro took about eleven seconds.",
"Our Rust powered workflow finished in under half a second.",
"But did it find the same structures?",
"All four hundred and thirty one structures matched.",
"Now you can change the cutoff, rerun the analysis, and see which peaks survive.",
"Explore your own data with Astro Tree R S."
]
if __name__ == '__main__':
    root=Path(os.environ['KOKORO_DIR'])
    k=Kokoro(str(root/'kokoro-v1.0.onnx'), str(root/'voices-v1.0.bin'))
    for i,line in enumerate(lines):
        samples,sr=k.create(line,voice='af_heart',speed=1.01,lang='en-us')
        print(i,round(len(samples)/sr,2),line,flush=True)
        sf.write(root/f'line{i}.wav',samples,sr)
