# Save as Numpy

Right-click any variable during Python debugging to save it as a `.npy` file — supports **NumPy arrays**, **PyTorch tensors** (even on GPU!), and basic array-like objects.

## ✨ Features

- **One-click save**: Select variable → right-click → “Save as Numpy”
- Saves to `./tmp/<variable>.npy` (auto-creates `tmp/` folder)
- Handles GPU tensors: automatically calls `.detach().cpu().numpy()`
- Works with lists, tuples, and other array-convertible types
- Zero code changes required

## ▶️ Usage

1. Start a **Python debug session** (`F5`)
2. In your code, **select a variable name** (e.g., `loss`, `embeddings`)
3. **Right-click → “Save as Numpy”**
4. Find the file in `./tmp/` in your workspace root

> Requires `numpy` and (optionally) `torch` installed in your debug environment.

# Building

```
node -v
v20.19.6

npm -v
10.8.2

vsce --version
2.15.0
```

```
cd save-as-numpy
npm install
npm run compile
vsce package --no-dependencies
```
