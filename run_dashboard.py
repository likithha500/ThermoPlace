"""Convenience launcher for the ThermoPlace Interactive Simulation & Optimization Platform."""

import sys
import uvicorn

# @flows User -> UvicornServer via CLI -- "Launches FastAPI backend and serves built dashboard"
# @handles internal on UvicornServer -- "Binds local loopback interface 127.0.0.1:8000"
def main() -> None:
    port = 8000
    if len(sys.argv) > 1 and sys.argv[1].isdigit():
        port = int(sys.argv[1])
    print("=" * 70)
    print(f"  ThermoPlace Control Room running at http://127.0.0.1:{port}")
    print("  API docs available at http://127.0.0.1:{}/docs".format(port))
    print("=" * 70)
    uvicorn.run("backend.app:app", host="127.0.0.1", port=port, reload=False)


if __name__ == "__main__":
    main()
