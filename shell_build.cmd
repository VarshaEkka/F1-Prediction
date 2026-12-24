$folders = @(
    "data/raw",
    "data/processed",
    "data/external",
    "data/interim",
    "src/data",
    "src/features",
    "src/models",
    "src/evaluation",
    "src/prediction",
    "src/api",
    "src/utils",
    "app/backend",
    "app/frontend/css",
    "app/frontend/js",
    "app/frontend/assets",
    "models",
    "notebooks",
    "reports/figures",
    "tests"
)

foreach ($folder in $folders) {
    New-Item -ItemType Directory -Force -Path $folder | Out-Null
}