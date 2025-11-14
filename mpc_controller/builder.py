from pythonfmu.builder import FmuBuilder

# Build with dependencies
FmuBuilder.build_FMU(
    script_file="mpc.py",
    dest_dir="./",
    project_files=["requirements.txt"],
    include_resources=True
)