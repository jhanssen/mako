#!/bin/sh
# Downloads a model mako runs from Hugging Face, at the repository revisions this version of mako was tested with,
# and checks each file's size and SHA-256. Interrupted downloads resume; files already complete are kept.
#   tools/mako-download.sh <model> [--vision] [--dspark] [--dfly2] [--ablate] [--dir DIR] [--no-verify] [--recheck] [--dry-run]
#                          [--curl]
# With the hf CLI when it is installed (Xet storage, its saved login), else with curl. HF_TOKEN, when set, is sent with
# each request.
set -eu

usage() {
    cat >&2 <<'EOF'
usage: mako-download.sh <model> [--vision] [--dspark] [--dfly2] [--ablate] [--dir DIR] [--no-verify] [--recheck]
                        [--dry-run] [--curl]

models:
  glm           GLM-5.3-Flash, Maya-S-v2 IQ2_XXS (96.5 GB)
  ds            DeepSeek-V4.1-Flash-1017, Maya-S IQ2_XXS with its Engram tables (339 GB)
  ds-ista-xs    DeepSeek-V4.1-Flash-1017, ISTA GSQ-RCO IQ2_XS and the IQ4_NL Engram file (266 GB)
  ds-ista-xxs   DeepSeek-V4.1-Flash-1017, ISTA GSQ-RCO IQ2_XXS and the IQ4_NL Engram file (249 GB)
  ds-1214-xs    DeepSeek-V4.1-Flash-1214, AtomicChat GSQ-RCO IQ2_XS and its IQ4_NL Engram file (292 GB)
  hy4f          Hy4-flash, Maya-M IQ3_XXS with its n-gram table (132 GB)

  --vision      the vision projector (0.8-1.2 GB; mako_serve --mmproj)
  --dspark      DeepSeek's DSpark drafter (8-8.5 GB; mako_serve --dspark)
  --dfly2       Hy4-flash's DFly2 drafter (1.7 GB, Tencent's last shard; mako_serve --dfly2)
  --ablate      the model's refusal ablation file (3-4 MB; mako_serve --ablate)
  --dir DIR     where to put the files (default ~/models/<model>)
  --no-verify   skip the SHA-256 check (sizes are still checked)
  --recheck     also check the SHA-256 of files already in DIR
  --dry-run     list the files and the space needed, download nothing
  --curl        download with curl even when the hf CLI is installed
EOF
    exit 2
}

# Repositories and the revisions the files below are from.
repo_glm=peasantsmith/GLM-5.3-Flash-Maya-GGUF@f16ee4ba50d8fd2bb726ea1862ca6ca14ba188da
repo_ds=peasantsmith/DeepSeek-V4.1-Flash-1017-Maya-GGUF@d1fc01009f21e26157acb6858c315d0365483b72
repo_unsloth=unsloth/GLM-5.3-Flash-GGUF@a38483c8cd5df544f53d70fb281afe97369d5ab6
repo_ista=ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF@a419d74cd28d5b9f8c5e2b9077d11a609c17bc32
repo_ac=AtomicChat/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF@b2a70d8f89091a067b597504f0c937904c83813a
repo_abl=skafte/mako-ablations@9c1db7a48d7809efecae6d48f21766398a765541
repo_hy4f=peasantsmith/Hy4-Flash-Maya-GGUF@61b46da72d98a5227bfb5fd41505d4ca337af1d3
repo_tencent=tencent/Hy4-flash@b2498eba6a1a3f9bbcab4190bc1313a3c7010c2f

# group repo path size sha256
manifest() {
    cat <<'EOF'
glm glm Maya-S-v2-IQ2_XXS/GLM-5.3-Flash-Maya-S-v2-IQ2_XXS-00001-of-00003.gguf 47835993056 e56ef50efd71d81ddf6249e08bd2ef5af96ed348c2b7a004491d46168d0ecaa7
glm glm Maya-S-v2-IQ2_XXS/GLM-5.3-Flash-Maya-S-v2-IQ2_XXS-00002-of-00003.gguf 47797478080 2d65d88a69f8dc124c8d24bd33b33161ddab218918b4253ad4f500aeede84df5
glm glm Maya-S-v2-IQ2_XXS/GLM-5.3-Flash-Maya-S-v2-IQ2_XXS-00003-of-00003.gguf 835121120 a6a981c4fee7a53d78bdbd97d8f465d48ddf439cf938ff90617f395e0351b5a6
glm-vision unsloth mmproj-BF16.gguf 1164010176 82b7adb44411dbb298b1c689567804e5ed0790d80f308ed8b5b6b8ac0527d2ac
ds ds Maya-S/DeepSeek-V4.1-Flash-1017-Maya-S-IQ2_XXS-00001-of-00006.gguf 47887697312 1f3437f57042e69f94c141ffbcba0d5610dab63feb07244fb468be4940d6763f
ds ds Maya-S/DeepSeek-V4.1-Flash-1017-Maya-S-IQ2_XXS-00002-of-00006.gguf 47669578400 66501fee8702ffd54e6f065323ab54bb3150d20b10b01922c589e7462c7b5ba6
ds ds Maya-S/DeepSeek-V4.1-Flash-1017-Maya-S-IQ2_XXS-00003-of-00006.gguf 47103347360 3195b23f33337c46a07c48583946d99147c3635412bc4adc6acdc4cf42bf30ad
ds ds Maya-S/DeepSeek-V4.1-Flash-1017-Maya-S-IQ2_XXS-00004-of-00006.gguf 35532532032 d60dba35fac9601cd5c6026439dd980c457a5bb1c009192ea539b220108ea0db
ds ds Maya-S/DeepSeek-V4.1-Flash-1017-Maya-S-IQ2_XXS-00005-of-00006.gguf 80641295472 c98d46f96a25d17c4c54da5a60782c130255c364a22e621ea28d5c98a692ceb2
ds ds Maya-S/DeepSeek-V4.1-Flash-1017-Maya-S-IQ2_XXS-00006-of-00006.gguf 80643503412 98d65ef4f36e0b193935d44c3586241ca09b1b47e90f118e85332cfdb5860263
dspark ds dspark/dspark.bin 7967616768 42df65159f980a9189d80597e42b30012c7b10e0dd385a47051f3b2fd659bb7b
dspark ds dspark/dspark.json 96965 639c3144bca8cfe4db59057047dca40411f0cc732796e2a9321feb98fee2295f
glm-abl abl glm-5.3-flash/refusal-3dir.abl 4423736 d75f26455b9dd26a99eb604ad21b233485da6f181ae922c47f417208bbde33c5
ds-abl abl deepseek-v4.1-flash-1017/refusal.abl 3276856 b8c10979b684ea4c84c3146d69bef5313cd84a21e6391f2e1b97a9fabe094994
ds1214-abl abl deepseek-v4.1-flash-1214/refusal.abl 3276856 12b4c18c91e9d924ec4c197525a3a7e48b31246256b11a478135aa7b8042b7fd
hy4f-abl abl hy4-flash/refusal.abl 8257688 72cc9b29c9081fb230c173aac2cfef812f612d3d7839dafc4411efb27483a12f
ds-vision ista mmproj-DeepSeek-V4.1-Flash-1017-BF16.gguf 972208096 0fdc4b7693f287e9665940cf42bd39c546ffe4f0def89c569d7d0e45d60d2df1
ista-xs ista DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS-00001-of-00006.gguf 5780704 0182a2a1f42d319a0dbc6e34aa82a063880c069fe3aafbbea86018f386e64e5f
ista-xs ista DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS-00002-of-00006.gguf 39581533600 5c88039fa640460a9fc3465a6dfcd162a4083dd738d55e5b52e025be14555a08
ista-xs ista DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS-00003-of-00006.gguf 39417972640 0fddebfd05f0a36cfd107ba5dfd2547e64df61adbab39560a5a5f5521ca099a5
ista-xs ista DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS-00004-of-00006.gguf 39079187648 c577a43c6e6e615838a1655a0b162541edeac6f36542f08c4a9593a70dcaf500
ista-xs ista DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS-00005-of-00006.gguf 37141423776 851d8605bf504962054d17ea8a0d9e2e0a228d085d396bd865a4de9f16d90fbd
ista-xxs ista DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XXS-00001-of-00006.gguf 5780704 f356f198561f56df36f7ab92d7238a926646d76de992c34f15bcb939a5f529b9
ista-xxs ista DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XXS-00002-of-00006.gguf 39535781184 25af3785ccf925f54137e1ead4c481a8952315dc0b1af6519a99407f67bce8f3
ista-xxs ista DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XXS-00003-of-00006.gguf 39736712000 8168d0998fc494def2e1952d83c131425a108660aae9d29190f5a8670ab62b48
ista-xxs ista DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XXS-00004-of-00006.gguf 39036908384 9eb9b4de1968f150dfc207eb31c27be9cd9b5666a9a6246bde8a22b184b4bee0
ista-xxs ista DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XXS-00005-of-00006.gguf 19923784832 7e35f6b4e6fc46f6c4b152b593d84d683c5ece695ae6ad734f556198c041bec1
ista-engram ista DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf 110595290816 3dac4c54893ad7aa89103c0028500eadc78e74112cef3a2930a97e67dc9fb4f3
ac-xs ac IQ2_XS/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XS-00001-of-00007.gguf 5779232 5ef51ba8a14107cb4d9f331f2cc2aa6135c35804747b59e8c71d39bf2e4182fa
ac-xs ac IQ2_XS/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XS-00002-of-00007.gguf 455086304 88b0e2a33ccf45dc836aeeba101f00b66af255c675dcece7e72c59fad96d0c84
ac-xs ac IQ2_XS/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XS-00003-of-00007.gguf 110595290592 b3540b5769fe93263ecaad4d231cfc66cc68bc777b9f333193ba228578530b93
ac-xs ac IQ2_XS/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XS-00004-of-00007.gguf 48206071360 0748bdc91ad7b6f1682f310576c588240c64092481d30266bfb9477ae97bc336
ac-xs ac IQ2_XS/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XS-00005-of-00007.gguf 48308041888 adf70c61c3e41cbb74faab159f796ba5b3d4d86adca45f4c75db8427cd59b7a4
ac-xs ac IQ2_XS/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XS-00006-of-00007.gguf 47699866560 827e3f0aeb9d9bfeaad5920a711c233ca7e1cf5771900fc5bfd91b2df8277e9d
ac-xs ac IQ2_XS/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XS-00007-of-00007.gguf 36896523616 2e6b88991ec7d2a73e2b91520ecf08cc64d1d62ed2b3d599b43a80c132bb5b7d
ds1214-dspark ac DeepSeek-V4.1-Flash-1214-DSpark.gguf 8506279680 d469e2c3f121d89beeb6967e9c4e487372a7d96654bcb6c5c3e7304d2322cb6c
ds1214-vision ac mmproj-DeepSeek-V4.1-Flash-1214-BF16.gguf 972208064 f64f55130b490ef480df81e86a6cfcdc03e644e0213168428633bc1cca7d1437
hy4f-m hy4f Maya-M/Hy4-Flash-Maya-M-IQ3_XXS-00001-of-00002.gguf 68391812128 9ef12ab340a06b631069f99b9faccc9e99b686cf9d98b74bb872c4923e4732af
hy4f-m hy4f Maya-M/Hy4-Flash-Maya-M-IQ3_XXS-00002-of-00002.gguf 63360616160 5819578b52eb1cda0945a716e0575331406d976b6eebc74db8544b3d478ad244
hy4f-vision hy4f Maya-M/mmproj-Hy4-Flash-Maya-M.gguf 784524096 09fdf3964ecb185340fa2d4426f1fcc51e3286d687d468d4b4d5988ab358769f
hy4f-dfly2 tencent model-00148-of-00148.safetensors 1691383434 9e65e4e71345913784004a081ea3831b34d666e46bb6ba36dc3c6d3798b76ac3
EOF
}

[ $# -ge 1 ] || usage
model=$1
shift
vision=0 dspark=0 dfly2=0 ablate=0 verify=1 recheck=0 dry=0 dir= curl=0
while [ $# -gt 0 ]; do
    case $1 in
    --curl) curl=1 ;;
    --vision) vision=1 ;;
    --dspark) dspark=1 ;;
    --dfly2) dfly2=1 ;;
    --ablate) ablate=1 ;;
    --no-verify) verify=0 ;;
    --recheck) recheck=1 ;;
    --dry-run) dry=1 ;;
    --dir) [ $# -ge 2 ] || usage; dir=$2; shift ;;
    *) usage ;;
    esac
    shift
done

case $model in
glm) groups=glm vgroup=glm-vision agroup=glm-abl link= ;;
ds) groups=ds vgroup=ds-vision agroup=ds-abl link= ;;
ds-ista-xs) groups="ista-xs ista-engram" vgroup=ds-vision agroup=ds-abl link=DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS ;;
ds-ista-xxs) groups="ista-xxs ista-engram" vgroup=ds-vision agroup=ds-abl link=DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XXS ;;
ds-1214-xs) groups=ac-xs vgroup=ds1214-vision agroup=ds1214-abl link= ;;
hy4f)
    groups=hy4f-m vgroup=hy4f-vision agroup=hy4f-abl link=
    if [ $dspark = 1 ]; then
        echo "--dspark: DeepSeek-V4.1's drafter only (Hy4-flash's: --dfly2)" >&2
        exit 2
    fi
    [ $dfly2 = 1 ] && groups="$groups hy4f-dfly2" ;;
*) usage ;;
esac
if [ $dfly2 = 1 ] && [ $model != hy4f ]; then
    echo "--dfly2: Hy4-flash's drafter only" >&2
    exit 2
fi
[ $vision = 1 ] && groups="$groups $vgroup"
[ $ablate = 1 ] && groups="$groups $agroup"
if [ $dspark = 1 ]; then
    case $model in
    glm) echo "--dspark: GLM-5.3 has no DSpark drafter (it drafts with its own MTP layer)" >&2; exit 2 ;;
    ds-ista-*) echo "note: the DSpark drafter has not been tried with the ISTA builds" >&2 ;;
    esac
    case $model in
    ds-1214-*) groups="$groups ds1214-dspark" ;;
    *) groups="$groups dspark" ;;
    esac
fi
dir=${dir:-$HOME/models/$model}

files=$(for want in $groups; do
    manifest | while read -r g repo path size sha; do
        if [ "$g" = "$want" ]; then echo "$repo $path $size $sha"; fi
    done
done)

# A file's place in DIR: the drafter keeps its folder, everything else goes in DIR itself.
dest_of() {
    case $1 in
    dspark/*) echo "$dir/$1" ;;
    *) echo "$dir/${1##*/}" ;;
    esac
}

fsize() { stat -L -f %z "$1" 2>/dev/null || echo 0; }

need=0 total=0
while read -r repo path size sha; do
    dest=$(dest_of "$path")
    total=$((total + size))
    if [ "$(fsize "$dest")" != "$size" ]; then
        need=$((need + size - $(fsize "$dest.part")))
    fi
done <<EOF
$files
EOF

gb() { echo "$1" | awk '{ printf "%.1f GB", $1 / 1e9 }'; }
echo "$model: $(echo "$files" | wc -l | tr -d ' ') files, $(gb $total), into $dir; $(gb $need) left to download"

if [ $dry = 1 ]; then
    echo "$files" | while read -r repo path size sha; do
        printf '  %-70s %s\n' "$(dest_of "$path")" "$(gb $size)"
    done
    exit 0
fi

mkdir -p "$dir"
free=$(($(df -k "$dir" | awk 'NR == 2 { print $4 }') * 1024))
if [ $need -gt $free ]; then
    echo "not enough space: $(gb $need) needed, $(gb $free) free on $dir" >&2
    exit 1
fi

check() { # file sha; a mismatch renames it to <name>.bad
    echo "     checking SHA-256"
    got=$(openssl dgst -sha256 -r "$1") || { echo "cannot compute the SHA-256 of $1" >&2; exit 1; }
    got=${got%% *}
    if [ "$got" != "$2" ]; then
        bad=$dest.bad
        mv "$1" "$bad"
        echo "${bad##*/}: SHA-256 $got, expected $2" >&2
        exit 1
    fi
}

download() { # repo path size sha
    eval "spec=\$repo_$1"
    url="https://huggingface.co/${spec%@*}/resolve/${spec#*@}/$2"
    dest=$(dest_of "$2")
    part=$dest.part
    if [ "$(fsize "$dest")" = "$3" ]; then
        echo "have ${dest##*/}"
        if [ $recheck = 1 ]; then check "$dest" "$4"; fi
        return
    fi
    mkdir -p "$(dirname "$dest")"
    if [ -n "$hf" ]; then
        # hf keeps the repository's folders under --local-dir (and its resume state in .cache there), so the file is
        # staged in DIR/.hf and moved into place once checked.
        part=$hf/$2
        echo "get  ${dest##*/} ($(gb $3))"
        hf download "${spec%@*}" "$2" --revision "${spec#*@}" --local-dir "$hf" >/dev/null
    else
        [ "$(fsize "$part")" -gt "$3" ] && rm -f "$part"
        if [ "$(fsize "$part")" != "$3" ]; then
            echo "get  ${dest##*/} ($(gb $3))"
            set -- "$@" "$url" "$part"
            if [ -n "${HF_TOKEN:-}" ]; then
                # The token goes in through a config on standard input, not the command line (visible in ps).
                printf 'header = "Authorization: Bearer %s"\n' "$HF_TOKEN" |
                    curl -fL --retry 10 --retry-delay 5 --retry-all-errors -C - -K - -o "$6" "$5"
            else
                curl -fL --retry 10 --retry-delay 5 --retry-all-errors -C - -o "$6" "$5"
            fi
        fi
    fi
    if [ "$(fsize "$part")" != "$3" ]; then
        echo "${dest##*/}: $(fsize "$part") bytes, expected $3" >&2
        exit 1
    fi
    if [ $verify = 1 ]; then check "$part" "$4"; fi
    mv "$part" "$dest"
}

hf=
if [ $curl = 0 ] && command -v hf >/dev/null 2>&1; then
    hf=$dir/.hf
    echo "downloading with $(command -v hf)"
fi
while read -r repo path size sha; do
    download "$repo" "$path" "$size" "$sha" </dev/null
done <<EOF
$files
EOF
if [ -n "$hf" ]; then rm -rf "$hf"; fi

# The ISTA builds open the shared Engram file as their last shard.
if [ -n "$link" ]; then
    ln -sf DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf "$dir/$link-00006-of-00006.gguf"
fi

first=$(echo "$files" | awk 'NR == 1 { print $2 }')
first=$(dest_of "$first")
here=$(cd "$(dirname "$0")" && pwd)
bin=
for b in "$here" "$here/../build/tools"; do
    [ -x "$b/mako_serve" ] && bin=$(cd "$b" && pwd)/ && break
done
# A word for the shell: quoted when it holds anything else than these characters.
q() {
    case $1 in
    *[!A-Za-z0-9_./~:=+-]*) printf "'%s'" "$(printf '%s' "$1" | sed "s/'/'\\\\''/g")" ;;
    *) printf '%s' "$1" ;;
    esac
}
# The extra options, for the command line and for the preset.
extra= json=
opt() { # name value
    extra="$extra $1 $(q "$2")"
    case $2 in
    [0-9]*) json=$(printf '%s,\n    "%s": %s' "$json" "$1" "$2") ;;
    *) json=$(printf '%s,\n    "%s": "%s"' "$json" "$1" "$2") ;;
    esac
}
[ $vision = 1 ] && opt --mmproj "$(dest_of "$(echo "$files" | awk '/mmproj/ { print $2 }')")"
if [ $dspark = 1 ]; then
    case $model in
    ds-1214-*) opt --dspark "$(dest_of DeepSeek-V4.1-Flash-1214-DSpark.gguf)" ;;
    *) opt --dspark "$dir/dspark" ;;
    esac
fi
[ $dfly2 = 1 ] && opt --dfly2 "$(dest_of model-00148-of-00148.safetensors)"
[ $ablate = 1 ] && opt --ablate "$(dest_of "$(echo "$files" | awk '/\.abl / { print $2 }')")"
case $model in ds-ista-*) opt --miss-penalty 0.1 ;; esac

echo
echo "done. Once per model (which experts start in memory):"
echo "  $(q "${bin}mako_calibrate") $(q "$first")"
echo "then:"
echo "  $(q "${bin}mako_serve") $(q "$first")$extra --port 8080 --ctx 65536"
echo "or as a preset (~/Library/Application Support/mako/presets.json, --preset $model):"
printf '  "%s": {\n    "model": "%s"%s\n  }\n' "$model" "$first" "$json"
