# keep.sh <pdf> <directory>: runs `shannoff encode` and keeps what its steps read and write, for parity.mjs.
set -e
mkdir -p "$2/bin"
export KEEP=$(realpath "$2")
for tool in jb2merge shn digitguard; do
  cat > "$KEEP/bin/$tool" <<END
#!/bin/bash
$(command -v $tool) "\$@"; code=\$?
for a in "\$@"; do case \$a in */pages.txt) cp \$(dirname \$a)/{ink*,*.scan} "\$KEEP" 2>/dev/null;; esac; done
exit \$code
END
  chmod +x "$KEEP/bin/$tool"
done
PATH=$KEEP/bin:$PATH shannoff encode "$1" "$KEEP/native.shnf" --force
