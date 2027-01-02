"""Put the documentation of one version on the branch gh-pages, next to that of the other versions.

    python doc/deploy.py doc/build/html main --base URL          # after every push to the main branch
    python doc/deploy.py doc/build/html 1.2.0 --base URL         # after the tag 1.2.0
    python doc/deploy.py --remove 1.2.0 --base URL               # takes a withdrawn release from the site

URL is the address of the site, such as https://name.github.io/package/. The site has one folder for each release, which stays as it is unless its tag is built again, and the folder `main`, which is replaced. At its root are

- ``versions.json``, from which the menu of versions on every page is made, also on the pages of old releases;
- ``index.html``, which leads to the latest release, or to `main` as long as there is none;
- ``404.html``, which leads addresses without a version, such as those from before the versions, to the same page of the latest release.

Only the standard library and git are used. If another run was faster, the branch is read again and the work repeated."""
import argparse
import json
import os
import re
import shutil
import subprocess
import tempfile

INDEX = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>Documentation</title>
<meta http-equiv="refresh" content="0; url={latest}/"><link rel="canonical" href="{base}{latest}/"></head>
<body><p>The documentation of the latest version is <a href="{latest}/">here</a>.</p></body></html>
"""
MISSING = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>Page not found</title>
<script>
  // addresses without a version belong to the latest release
  var base = new URL({base}).pathname, path = location.pathname, versions = {versions};
  var rest = path.indexOf(base) === 0 ? path.slice(base.length) : "";
  if (rest && versions.indexOf(rest.split("/")[0]) < 0) location.replace(base + {latest} + "/" + rest + location.search + location.hash);
</script></head>
<body><p>This page does not exist in this version. <a href="{home}{first}/">Start page of the documentation</a></p></body></html>
"""


def order(name):
    """Key that sorts 1.2.0rc1 < 1.2.0 < 1.10.0; None for `main` and other names."""
    m = re.fullmatch(r"v?(\d+(?:\.\d+)*)(.*)", name)
    if not m:
        return None
    n = tuple(map(int, m[1].split(".")))
    final = not m[2] or m[2].startswith((".post", "-post", "post"))
    return n + (0,) * (6 - len(n)), final, tuple((1, int(x), "") if x.isdigit() else (0, 0, x) for x in re.findall(r"\d+|[a-z]+", m[2]))


def arrange(site, html, version, base, first=None):
    """Put the pages of one version into the site and write the files at its root.

    Parameters
    ----------
    site, html : str
        Folder of the whole site and folder of the new pages; without `html` the version is removed.
    version : str
        ``main`` or the number of a release.
    base : str
        Address of the site, with a slash at the end.
    first : str, optional
        Release to which pages at the root belong, from before there were versions. They move to its folder.

    Returns
    -------
    list of dict
        Contents of ``versions.json``."""
    if version != "main" and order(version) is None:
        raise ValueError(f"version {version!r}: use main or a number such as 1.2.0")
    if html is None and not os.path.isdir(os.path.join(site, version)):
        raise ValueError(f"the site has no version {version}")
    if html is not None and not os.path.isfile(os.path.join(html, "index.html")):
        raise ValueError(f"{html} contains no index.html")
    keep = {".git", ".nojekyll", "CNAME"}
    if os.path.exists(os.path.join(site, "objects.inv")):
        if not first or order(first) is None:
            raise ValueError("the site has pages without a version: give their release with --first")
        os.mkdir(os.path.join(site, first))
        for n in os.listdir(site):
            if n not in keep and n != first:
                shutil.move(os.path.join(site, n), os.path.join(site, first, n))
    target = os.path.join(site, version)
    shutil.rmtree(target, ignore_errors=True)
    if html is not None:
        shutil.copytree(html, target, ignore=shutil.ignore_patterns(".doctrees", ".buildinfo"))
    names = [n for n in os.listdir(site) if n != "main" and order(n) and os.path.isfile(os.path.join(site, n, "index.html"))]
    names.sort(key=order, reverse=True)
    final = [n for n in names if order(n)[1]]
    latest = (final or names or ["main"])[0]
    r = [dict(name="main (development)", version="main", url=f"{base}main/")] if os.path.isdir(os.path.join(site, "main")) else []
    for n in names:
        r.append(dict(name=f"{n} (latest)" if n == latest else n, version=n, url=f"{base}{n}/", **(dict(preferred=True) if n == latest else {})))
    write = lambda n, t: open(os.path.join(site, n), "w", encoding="utf-8").write(t)
    write("versions.json", json.dumps(r, indent=1) + "\n")
    write("index.html", INDEX.format(latest=latest, base=base))
    write("404.html", MISSING.format(base=json.dumps(base), versions=json.dumps(sorted(names) + ["main"]), latest=json.dumps(latest), home=base, first=latest))
    write(".nojekyll", "")
    return r


def git(*a, cwd, **k):
    return subprocess.run(["git", *a], cwd=cwd, check=True, **k)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("html", nargs="?", help="folder with the new pages")
    p.add_argument("version", nargs="?", help="main or the number of a release")
    p.add_argument("--remove", metavar="VERSION", help="remove the pages of this version instead")
    p.add_argument("--base", required=True, help="address of the site, such as https://name.github.io/package/")
    p.add_argument("--first", help="release of the pages that are at the root without a version")
    p.add_argument("--remote", help="address of the repository, by default that of origin")
    p.add_argument("--branch", default="gh-pages")
    a = p.parse_args()
    if bool(a.remove) == bool(a.version) or bool(a.remove) == bool(a.html):
        p.error("a folder and a version are needed, or --remove with a version")
    version = a.remove or a.version
    here = os.getcwd()
    out = lambda *q: subprocess.run(["git", *q], cwd=here, check=True, capture_output=True, text=True).stdout.strip()
    remote, commit = a.remote or out("remote", "get-url", "origin"), out("rev-parse", "--short", "HEAD")
    # actions/checkout keeps the token of the workflow in the configuration of the clone: a new clone needs it as well
    extra = subprocess.run(["git", "config", "--get-regexp", r"^http\..*\.extraheader$"], cwd=here, capture_output=True, text=True).stdout.strip()
    env = dict(os.environ)
    if extra:
        key, value = extra.splitlines()[0].split(" ", 1)
        env.update(GIT_CONFIG_COUNT="1", GIT_CONFIG_KEY_0=key, GIT_CONFIG_VALUE_0=value)
    for attempt in range(5):
        with tempfile.TemporaryDirectory() as t:
            site = os.path.join(t, "site")
            # not in the clone of the package, whose configuration would send the token a second time
            found = subprocess.run(["git", "ls-remote", "--exit-code", "--heads", remote, a.branch], cwd=t, env=env, stdout=subprocess.DEVNULL).returncode
            if found == 0:
                git("clone", "-q", "--depth", "1", "--branch", a.branch, remote, site, cwd=t, env=env)
            elif found != 2:                    # 2: there is no such branch yet
                raise SystemExit(f"{remote} cannot be read")
            else:
                git("init", "-q", site, cwd=t)
                git("checkout", "-q", "--orphan", a.branch, cwd=site)
                git("remote", "add", "origin", remote, cwd=site)
            for v in arrange(site, a.html, version, a.base.rstrip("/") + "/", a.first):
                print(v["name"], v["url"])
            git("add", "-A", ".", cwd=site)
            if subprocess.run(["git", "diff", "--cached", "--quiet"], cwd=site).returncode == 0:
                print("nothing has changed")
                return
            git("-c", "user.name=github-actions[bot]", "-c", "user.email=41898282+github-actions[bot]@users.noreply.github.com", "commit", "-q", "-m", f"Documentation of {version} removed" if a.remove else f"Documentation of {version}, commit {commit}", cwd=site)
            if subprocess.run(["git", "push", "-q", "origin", f"HEAD:{a.branch}"], cwd=site, env=env).returncode == 0:
                return
            print(f"attempt {attempt + 1}: another run was faster")
    raise SystemExit("the pages could not be pushed")


if __name__ == "__main__":
    main()
