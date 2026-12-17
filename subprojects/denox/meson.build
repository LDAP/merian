project('denox')

if host_machine.system() != 'linux' or host_machine.cpu_family() != 'x86_64'
    error('No prebuilt denox package for this platform. Use MERIAN_DENOX or PATH.')
endif

fs = import('fs')
py = import('python').find_installation('python3')
package = 'denox-linux-x86_64'
url = 'https://github.com/kistenklaus/denox/releases/download/latest/' + package + '.tar.gz'
package_dir = meson.current_build_dir() / package

download_script = '''
from pathlib import Path
import sys, tarfile, tempfile, urllib.request

url, package = sys.argv[1], Path(sys.argv[2])
try:
    with tempfile.TemporaryDirectory(dir=package.parent) as tempdir:
        staging = Path(tempdir)
        with urllib.request.urlopen(url, timeout=30) as response:
            with tarfile.open(fileobj=response, mode='r|gz') as archive:
                archive.extractall(staging, filter='data')
        (staging / package.name).rename(package)
except (OSError, tarfile.TarError) as error:
    sys.exit(f'Prebuilt denox unavailable: {error}. Use MERIAN_DENOX or PATH.')
'''

if not fs.is_dir(package_dir)
    download = run_command(py, '-c', download_script, url, package_dir, check: false)
    if download.returncode() != 0
        error(download.stderr().strip())
    endif
endif

install_dir = get_option('libexecdir') / 'merian' / 'denox'
denox_executable = package_dir / 'bin' / 'denox'
installed_denox_executable = get_option('prefix') / install_dir / 'bin' / 'denox'

install_subdir(package_dir, install_dir: install_dir, strip_directory: true)
