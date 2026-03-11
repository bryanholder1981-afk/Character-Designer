# Toushin Spline Head Mapper

A lightweight Python desktop app that lets you:
- Draw a freehand guide line
- Convert it to a smooth spline
- Apply a Toushin head ratio from **1:5** to **1:8**
- Visualize head units distributed along the curve

## Requirements
- Python 3.10+ (tested with 3.12)
- Tkinter (included with standard Python installers)

## Run
From the project folder:

```bash
python app.py
```

(Or use your full Python executable path on Windows if needed.)

## Usage
1. Click and drag on the canvas to draw your line.
2. Release mouse button to generate the spline.
3. Select a ratio (1:5, 1:5.5, ... 1:8).
4. Click **Apply Heads**.

## How head size is calculated
If curve length is $L$ and selected ratio is $r$, then head diameter is:

$$
head\_size = \frac{L}{r}
$$

Head markers are then sampled at equal arc-length steps along the spline.
