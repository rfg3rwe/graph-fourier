import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.image as mpimg


def extract_curve_from_image(image_path):
    """
    Extracts an approximate oscillating curve from a graph image.

    The function is written without OpenCV and uses only numpy + matplotlib.
    It finds dark pixels of the curve and converts them into x/y data.
    """
    image = mpimg.imread(image_path)

    if image.dtype != np.float32 and image.dtype != np.float64:
        image = image.astype(float) / 255.0

    if image.ndim == 3:
        rgb = image[:, :, :3]
        gray = rgb.mean(axis=2)
    else:
        gray = image

    height, width = gray.shape

    # Dark pixels include the curve and axes. The ECG-like curve is kept by
    # filtering out long straight axis/grid elements and using the upper graph area.
    dark = gray < 0.28

    # Remove most of the text/caption area at the bottom.
    dark[int(height * 0.78):, :] = False

    # Ignore the very left border and right border.
    dark[:, :int(width * 0.04)] = False
    dark[:, int(width * 0.98):] = False

    xs = []
    ys = []

    for x in range(width):
        y_positions = np.where(dark[:, x])[0]
        if len(y_positions) == 0:
            continue

        # Prefer pixels above the horizontal axis and below the top labels.
        y_positions = y_positions[(y_positions > int(height * 0.06)) &
                                  (y_positions < int(height * 0.72))]
        if len(y_positions) == 0:
            continue

        # The actual signal is usually a compact group of dark pixels.
        # Median is robust enough for the demonstration image.
        y = np.median(y_positions)
        xs.append(x)
        ys.append(y)

    if len(xs) < 10:
        raise ValueError("Could not extract enough points from the image.")

    xs = np.array(xs, dtype=float)
    ys = np.array(ys, dtype=float)

    # Convert image coordinates to graph coordinates.
    x_norm = (xs - xs.min()) / (xs.max() - xs.min())
    y_signal = -(ys - np.mean(ys))
    y_signal = y_signal / np.max(np.abs(y_signal))

    # Interpolate to a uniform grid.
    x_uniform = np.linspace(0.0, 1.0, 1024)
    y_uniform = np.interp(x_uniform, x_norm, y_signal)
    y_uniform -= np.mean(y_uniform)

    return x_uniform, y_uniform


def fourier_transform_graph(x, y, harmonics=40):
    """
    Applies Fourier decomposition to any graph represented by arrays x and y.

    Returns:
        reconstructed graph using the chosen number of harmonics.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    if x.ndim != 1 or y.ndim != 1:
        raise ValueError("x and y must be one-dimensional arrays.")
    if len(x) != len(y):
        raise ValueError("x and y must have the same length.")
    if len(x) < 2:
        raise ValueError("At least two points are required.")

    n = len(y)
    spectrum = np.fft.rfft(y)
    limited_spectrum = np.zeros_like(spectrum)

    keep = min(harmonics + 1, len(spectrum))
    limited_spectrum[:keep] = spectrum[:keep]

    y_reconstructed = np.fft.irfft(limited_spectrum, n=n)
    return y_reconstructed


def plot_fourier_result(x, y, y_fourier, output_path="fourier.png"):
    plt.figure(figsize=(10, 5))
    plt.plot(x, y, label="Исходный график")
    plt.plot(x, y_fourier, label="После преобразования Фурье")
    plt.title("Преобразование Фурье колебательного графика")
    plt.xlabel("t")
    plt.ylabel("U")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.show()


def main():
    image_path = os.path.join("images", "graph.jpg")
    x, y = extract_curve_from_image(image_path)
    y_fourier = fourier_transform_graph(x, y, harmonics=40)
    plot_fourier_result(x, y, y_fourier, output_path="fourier.png")


if __name__ == "__main__":
    main()
