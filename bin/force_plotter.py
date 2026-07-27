import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.lines import Line2D
import numpy as np
import os, csv

from typing import Any
plt: Any = plt
# -----------------------------------------------------------------------------------------------------------
class FTPlotter():
    def __init__(self) -> None:
        self.data_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
        self.csv_file = os.path.join(self.data_path, "ft_data.csv")
        if not os.path.exists(self.csv_file):
            raise FileNotFoundError(f"CSV file not found: {self.csv_file}")

        self.data_map = self.get_data_map()
        self.interval = 0.005 # 5ms
        self.max_samples = 5000
# -----------------------------------------------------------------------------------------------------------
    def get_data_map(self) -> dict[str, dict[str, float]]:
        with open(self.csv_file, newline='') as f:
            reader = csv.reader(f)
            header = next(reader)

        data_map: dict[str, dict[str, float]] = {}
        for col in header:
            if '_' in col:
                data_type, name = col.split('_', 1)
                if name not in data_map:
                    data_map[name] = {}
                data_map[name][data_type] = 0

        # Synthetic residual trace (comp - contact) = live gravity-compensation
        # error, wherever both channels exist (fx..tz). Computed in animate().
        for types in data_map.values():
            if "comp" in types and "contact" in types:
                types["resid"] = 0

        return data_map
# -----------------------------------------------------------------------------------------------------------
    def run(self) -> None:
        fig, axes = plt.subplots(len(self.data_map), 1, sharex=True, figsize=(8, 12))
        lines: dict[tuple[str, str], Line2D] = {}  # (id, type) -> Line2D object
        if len(self.data_map) == 1:
            axes = [axes]
        
        for ax, name in zip(axes, self.data_map):
            ax.set_title(f"{name}")
            for val in self.data_map[name]:
                # start with an empty line for each type
                line, = ax.plot([], [], label=f"{val}_{name}")
                lines[(name, val)] = line
            ax.legend(loc="upper right")
            ax.set_ylabel(".")
            # ax.set_xlabel("Time (s)")
            # ylims = 0.02
            # ax.set_ylim([-ylims, ylims])
            ax.set_xlim([0, self.max_samples * self.interval])

        axes[-1].set_xlabel("Time (s)")

        def animate(frame: int) -> list[Any]:
            # read previous max_samples data & update plots
            df = pd.read_csv(self.csv_file).tail(self.max_samples) # type: ignore
            x = np.arange(len(df), dtype=float) * self.interval
                    
            for i, name in enumerate(self.data_map):
                for val in self.data_map[name]:
                    line = lines[(name, val)]
                    if val == "resid":
                        y: np.ndarray[Any, Any] = (df[f"comp_{name}"].to_numpy(dtype=float)  # type: ignore
                                                   - df[f"contact_{name}"].to_numpy(dtype=float))
                    else:
                        y = df[f"{val}_{name}"].to_numpy(dtype=float)  # type: ignore
                    line.set_data(x, y)

                ax = axes[i]
                ax.relim()
                ax.autoscale_view()

            return list(lines.values())

        ani = animation.FuncAnimation( # type: ignore
            fig,
            animate,
            interval=500,
            blit=False,
            cache_frame_data=False
        )

        plt.tight_layout()
        plt.show()
# -----------------------------------------------------------------------------------------------------------
def main() -> None:
    ft_plotter = FTPlotter()
    ft_plotter.run()
# -----------------------------------------------------------------------------------------------------------
if __name__ == "__main__":
    main()