"""Make a release: version, change log, citation, commit and tag, all of them local. docs/RELEASE.md describes the whole way.

    python jobs/release.py 0.1.0                  # today; --date 2027-01-05 for another day, --next 0.1.1 for another version afterwards
    python jobs/release.py --check 0.1.0          # version, change log and citation belong to this tag (the workflows ask this)
    python jobs/release.py --notes 0.1.0          # the notes of the release, from CHANGELOG.md
    python jobs/release.py --dist dist 0.1.0      # contents of the source package and of the wheels in a folder; --all: every system and Python is there

The version stands in one place, `__version__` in python/<package>/__init__.py; pyproject.toml reads it there. The first command makes two commits: the release,
which gets the tag, and the start of the next version with the ending .dev0. Nothing is pushed. Only the standard library and git are used."""
import argparse
import datetime
import glob
import json
import os
import re
import subprocess
import sys
import tarfile
import zipfile

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
INIT = glob.glob(os.path.join(ROOT, "python", "*", "__init__.py"))[0]
NAME = os.path.basename(os.path.dirname(INIT))
LOG, CITATION = os.path.join(ROOT, "CHANGELOG.md"), os.path.join(ROOT, "CITATION.cff")
ZENODO = os.path.join(ROOT, ".zenodo.json")
NUMBER = r"\d+\.\d+\.\d+"
SYSTEMS = ["manylinux.*x86_64", "manylinux.*aarch64", "macosx.*arm64", "macosx.*x86_64", "win_amd64"]
PYTHONS = ["cp310", "cp311", "cp312", "cp313", "cp314"]
LARGEST = 100e6                                 # bytes of one file that PyPI accepts


def text(path):
    with open(path, encoding="utf-8") as f:
        return f.read()


def write(path, s):
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(s)


def version():
    return re.search(r'^__version__ = "(.*?)"$', text(INIT), re.M)[1]


def set_version(v):
    write(INIT, re.sub(r'^__version__ = ".*?"$', f'__version__ = "{v}"', text(INIT), flags=re.M))


def notes(v):
    """The section of one version in the change log, without its heading."""
    m = re.search(rf"^## {re.escape(v)}(?: [^\n]*)?\n(.*?)(?=^## |\Z)", text(LOG), re.M | re.S)
    return m[1].strip() if m else ""


def check_zenodo():
    """What does not fit between .zenodo.json and CITATION.cff. Zenodo reads only the first, GitHub only the second; a file that is not valid stops the archive of a release."""
    try:
        z = json.loads(text(ZENODO))
        title, creators = z["title"], z["creators"]
        orcids, licence = [c["orcid"] for c in creators if "orcid" in c], z["license"]
    except (OSError, ValueError, KeyError, TypeError) as e:
        return [f".zenodo.json: {type(e).__name__} {e}"]
    s, bad = text(CITATION), []
    if f"title: \"{title}\"" not in s or f"\nlicense: {licence}\n" not in s:
        bad.append(".zenodo.json has another title or licence than CITATION.cff")
    names = [n.split(", ")[0] for n in re.findall(r"^  (?:- name|  family-names): (.*)$", s, re.M)]
    if names != [c["name"].split(", ")[0] for c in creators] or orcids != re.findall(r"orcid.org/([\dX-]+)", s):
        bad.append(".zenodo.json has other authors than CITATION.cff, or another order")
    if "version" in z or "publication_date" in z:
        bad.append(".zenodo.json names a version or a date: Zenodo takes both from the release")
    return bad


def check(v):
    """What does not fit to the tag v."""
    bad = []
    if not re.fullmatch(NUMBER + r"(rc\d+)?", v):
        bad.append(f"the tag {v} is not a number such as 0.1.0 or 0.1.0rc1")
    if version() != v:
        bad.append(f"the version in {os.path.relpath(INIT, ROOT)} is {version()}")
    if not notes(v):
        bad.append(f"CHANGELOG.md has no section '## {v} (date)', or an empty one")
    if f"\nversion: {v}\n" not in text(CITATION) or "\ndate-released: " not in text(CITATION):
        bad.append(f"CITATION.cff has no 'version: {v}' with 'date-released:'")
    bad += check_zenodo()
    for f in glob.glob(os.path.join(ROOT, ".github", "workflows", "*.yml")):
        if "git+https" in text(f):
            bad.append(f"{os.path.basename(f)} installs a package from its repository and not from PyPI, see docs/RELEASE.md")
    return bad


def check_dist(folder, v, everything):
    """What is wrong with the files that would be published."""
    bad, files = [], sorted(glob.glob(os.path.join(folder, "*")))
    wheels = [f for f in files if f.endswith(".whl")]
    for f in files:
        base = os.path.basename(f)
        if base == f"{NAME}-{v}.tar.gz":
            with tarfile.open(f) as t:
                names = [n.split("/", 1)[1] for n in t.getnames() if "/" in n]
            allowed = rf"(src/[^/]+\.(cpp|hpp|inl)|python/{NAME}/[^/]+\.(py|js|css|html)|licenses/[^/]+\.txt|LICENSE|README\.md|CHANGELOG\.md|CITATION\.cff|CMakeLists\.txt|pyproject\.toml|PKG-INFO)"
            needed = ["LICENSE", "README.md", "PKG-INFO", "CMakeLists.txt"]
        elif base.startswith(f"{NAME}-{v}-") and base.endswith(".whl"):
            with zipfile.ZipFile(f) as z:
                names = [n for n in z.namelist() if not n.endswith("/")]
            info = rf"{NAME}-{re.escape(v)}\.dist-info/"
            allowed = rf"({NAME}/([^/]+\.(py|js|css|html)|_core\.[^/]+\.(so|pyd))|{info}(METADATA|WHEEL|RECORD|licenses/LICENSE|licenses/licenses/[^/]+\.txt|DELVEWHEEL|sboms/[^/]+)|{NAME}\.libs/(msvcp140[^/]*\.dll|\.load-order[^/]*))"      # the last ones: only on Windows, from delvewheel
            needed = [f"{NAME}-{v}.dist-info/licenses/LICENSE", f"{NAME}/__init__.py"]
            if sum(n.startswith(f"{NAME}/_core.") for n in names) != 1:
                bad.append(f"{base}: not exactly one kernel")
        else:
            bad.append(f"{base}: not a file of {NAME} {v}")
            continue
        bad += [f"{base}: {n} does not belong into it" for n in names if not re.fullmatch(allowed, n)]
        bad += [f"{base}: {n} is missing" for n in needed if n not in names]
        if not any("licenses/" in n and n.endswith("pybind11.txt") for n in names):
            bad.append(f"{base}: the licence of pybind11 is missing")
        if os.path.getsize(f) > LARGEST:
            bad.append(f"{base}: {os.path.getsize(f) / 1e6:.0f} MB")
    if everything:
        bad += [] if any(f.endswith(".tar.gz") for f in files) else ["no source package"]
        bad += [f"no wheel for {p}, {s}" for p in PYTHONS for s in SYSTEMS if not any(re.search(rf"-{p}-{p}-{s}\.whl$", f) for f in wheels)]
    print(f"{len(files)} files, {sum(map(os.path.getsize, files)) / 1e6:.1f} MB")
    return bad


def git(*a):
    return subprocess.run(["git", *a], cwd=ROOT, check=True, stdout=subprocess.PIPE, universal_newlines=True).stdout.strip()


def release(v, date, following):
    """Two commits and a tag."""
    if not re.fullmatch(NUMBER + r"(rc\d+)?", v):
        raise SystemExit(f"{v}: a number such as 0.1.0 or 0.1.0rc1 is needed")
    datetime.date(*map(int, date.split("-")))
    if git("status", "--porcelain", "--untracked-files=no"):
        raise SystemExit("there are changes without a commit")
    if git("tag", "-l", v):
        raise SystemExit(f"the tag {v} exists")
    log = text(LOG)
    if not notes("Unreleased"):
        raise SystemExit("CHANGELOG.md has no section '## Unreleased', or an empty one")
    a, b, c = map(int, re.match(NUMBER, v)[0].split("."))
    following = following or (v[:v.index("rc")] if "rc" in v else f"{a}.{b + 1}.0")
    set_version(v)
    write(LOG, log.replace("## Unreleased\n", f"## {v} ({date})\n", 1))
    s = re.sub(r"^(version|date-released): .*\n", "", text(CITATION), flags=re.M)
    write(CITATION, s.rstrip("\n") + f"\nversion: {v}\ndate-released: '{date}'\n")
    bad = check(v)
    if bad:
        git("checkout", "--", ".")
        raise SystemExit("\n".join(bad) + "\nnothing was changed")
    for page in ("README.md", "doc/source/installation.md"):                     # the note that there is no release yet
        write(page, re.sub(r"Not on PyPI yet: .*\n\n?", "", text(page)))
    git("commit", "-a", "-q", "-m", f"Version {v}")
    git("tag", "-a", v, "-m", f"{NAME} {v}")
    set_version(following + ".dev0")
    # after a release candidate the notes stay those of the release that comes
    write(LOG, log if "rc" in v else text(LOG).replace(f"## {v} ({date})\n", f"## Unreleased\n\n## {v} ({date})\n", 1))
    git("commit", "-a", "-q", "-m", f"Version {following}.dev0 begins")
    branch = git("rev-parse", "--abbrev-ref", "HEAD")
    print(f"Tag {v} and the start of {following}.dev0 are made, nothing is pushed.\n"
          f"  last rehearsal, all wheels, publishes nothing:  git push origin '{v}^{{commit}}:refs/heads/ci-wheels-{v}'\n"
          f"  the release:                                    git push origin {branch} {v}\n"
          f"  back, as long as nothing is pushed:             git tag -d {v} && git reset --hard HEAD~2")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("version")
    p.add_argument("--date", default=datetime.date.today().isoformat())
    p.add_argument("--next", help="number of the version after this one; the next minor version by default")
    p.add_argument("--check", action="store_true")
    p.add_argument("--notes", action="store_true")
    p.add_argument("--dist", metavar="FOLDER")
    p.add_argument("--all", action="store_true")
    a = p.parse_args()
    if a.notes:
        # one line for each paragraph: GitHub shows the line breaks of release notes
        t = re.sub(r"\n +(?=\S)", " ", notes(a.version))
        if not t:
            raise SystemExit(f"CHANGELOG.md has no section for {a.version}")
        sys.stdout.reconfigure(encoding="utf-8")
        print(t)
    elif a.check or a.dist:
        bad = check(a.version) if a.check else check_dist(a.dist, a.version, a.all)
        if bad:
            raise SystemExit("\n".join(bad))
        print(f"{NAME} {a.version} ok")
    else:
        release(a.version, a.date, a.next)


if __name__ == "__main__":
    main()
