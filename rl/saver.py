import pickle
import shutil
from datetime import datetime
from pathlib import Path


class ExperimentSaver:
    """Сохранение результатов."""

    def __init__(
        self,
        experiment_name: str | None,
        algorithm_name: str,
        root_dir: str = "experiments",
    ) -> None:
        """Сохранение результатов."""
        # Имя эксперимента.
        self.experiment_name = (
            datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
            if experiment_name is None
            else experiment_name
        )
        # Корневая директория проекта.
        # Тут пока захардокожено под текущий проект
        self.project_root = Path(__file__).resolve().parent / ".."
        # Директория, где сохраняем результаты эксперимента.
        self.experiment_dir = (
            self.project_root / root_dir / algorithm_name / self.experiment_name
        )
        self.experiment_dir.mkdir(parents=True, exist_ok=True)

    def save_pickle(self, data: object, filename: str) -> None:
        """Сохранение в пикл формате."""
        with open(self.experiment_dir / filename, "wb") as f:
            pickle.dump(data, f)

    def copy_file(self, source: str, filename: str) -> None:
        """Копирование файла."""
        shutil.copy2(self.project_root / source, self.experiment_dir / filename)
