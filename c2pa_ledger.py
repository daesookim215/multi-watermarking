"""Real C2PA manifests for the embedding-policy simulation.

Every hop signs a sidecar manifest (metadata never travels with the pixels):
c2pa.actions.v2, one c2pa.soft-binding assertion per watermark that links the
pixels to this manifest (every mark the party detected plus the one it embeds), and the parent manifests (those resolved by the marks the
party detected) as URN-referenced ingredients. A soft-binding registry maps
(alg, value) -> latest manifest URN, a repository maps URN -> manifest store.
Recovery: verified marks -> registry -> walk the manifest graph -> validate each.
"""

from __future__ import annotations

import base64
import datetime
import io
import json
from dataclasses import dataclass, field
from time import perf_counter

from PIL import Image

HOP_LABEL = "org.multiwm.hop"
DIGITAL_CAPTURE = "http://cv.iptc.org/newscodes/digitalsourcetype/digitalCapture"
# A recovered manifest is read against the redistributed pixels, so the hard binding
# is expected to fail; anything else is a real validation failure.
EXPECTED_CODES = frozenset({"assertion.dataHash.mismatch"})


def _soft_bindings(manifest: dict | None) -> int:
    if manifest is None:
        return 0
    return sum(a["label"].startswith("c2pa.soft-binding") for a in manifest["assertions"])


def binding_alg(method: str) -> str:
    return f"org.multiwm.{method}"


def binding_value(payload: str) -> str:
    return base64.b64encode(payload.encode("ascii")).decode("ascii")


@dataclass(frozen=True, slots=True)
class TestPki:
    """Run-time ES256 test CA and one signer leaf; nothing is written to disk."""
    chain_pem: bytes
    key_pem: bytes
    anchor_pem: bytes

    @classmethod
    def generate(cls) -> TestPki:
        from cryptography import x509
        from cryptography.hazmat.primitives import hashes, serialization
        from cryptography.hazmat.primitives.asymmetric import ec
        from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID

        def name(cn: str) -> x509.Name:
            return x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, cn),
                              x509.NameAttribute(NameOID.ORGANIZATION_NAME, "multiwm test")])

        now = datetime.datetime.now(datetime.timezone.utc)
        start, end = now - datetime.timedelta(days=1), now + datetime.timedelta(days=30)
        ca_key = ec.generate_private_key(ec.SECP256R1())
        ca = (x509.CertificateBuilder().subject_name(name("multiwm test CA")).issuer_name(name("multiwm test CA"))
              .public_key(ca_key.public_key()).serial_number(x509.random_serial_number())
              .not_valid_before(start).not_valid_after(end)
              .add_extension(x509.BasicConstraints(ca=True, path_length=0), critical=True)
              .add_extension(x509.KeyUsage(False, False, False, False, False, True, True, False, False), critical=True)
              .add_extension(x509.SubjectKeyIdentifier.from_public_key(ca_key.public_key()), critical=False)
              .sign(ca_key, hashes.SHA256()))
        key = ec.generate_private_key(ec.SECP256R1())
        leaf = (x509.CertificateBuilder().subject_name(name("multiwm party signer")).issuer_name(ca.subject)
                .public_key(key.public_key()).serial_number(x509.random_serial_number())
                .not_valid_before(start).not_valid_after(end)
                .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
                .add_extension(x509.KeyUsage(True, False, False, False, False, False, False, False, False), critical=True)
                .add_extension(x509.ExtendedKeyUsage([ExtendedKeyUsageOID.EMAIL_PROTECTION]), critical=False)
                .add_extension(x509.AuthorityKeyIdentifier.from_issuer_public_key(ca_key.public_key()), critical=False)
                .add_extension(x509.SubjectKeyIdentifier.from_public_key(key.public_key()), critical=False)
                .sign(ca_key, hashes.SHA256()))
        pem = serialization.Encoding.PEM
        return cls(leaf.public_bytes(pem) + ca.public_bytes(pem),
                   key.private_bytes(pem, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()),
                   ca.public_bytes(pem))


class C2paContext:
    """Signer and trust-configured context shared by all ledgers of a run."""

    def __init__(self, pki: TestPki) -> None:
        import c2pa

        self.c2pa = c2pa
        self.signer = c2pa.Signer.from_info(c2pa.C2paSignerInfo(b"es256", pki.chain_pem, pki.key_pem, None))
        settings = c2pa.Settings.from_dict({"verify": {"verify_trust": True},
                                            "trust": {"trust_anchors": pki.anchor_pem.decode()}})
        self.context = c2pa.Context(settings)


def png_bytes(image: Image.Image) -> bytes:
    with io.BytesIO() as buffer:
        image.save(buffer, "PNG", compress_level=1)
        return buffer.getvalue()


@dataclass(frozen=True, slots=True)
class C2paRecord:
    policy: str
    condition: str
    image: int
    hops: int
    verified_marks: int
    resolved_manifests: int  # distinct manifests the registry returned for verified marks
    recovered_hops: int
    h_chain_c2pa: float
    h_chain_sim: float
    agrees: bool
    manifests_read: int
    invalid_manifests: int  # manifests with a validation failure other than the expected hard-binding mismatch
    codes: list[str]
    mean_store_bytes: float
    sign_seconds: float
    recover_seconds: float


@dataclass(slots=True)
class C2paLedger:
    ctx: C2paContext
    policy: str
    condition: str
    image: int
    repository: dict[str, bytes] = field(default_factory=dict)
    registry: dict[tuple[str, str], str] = field(default_factory=dict)
    hop_urn: dict[int, str] = field(default_factory=dict)
    sign_seconds: float = 0.0
    example: dict | None = None
    record: C2paRecord | None = None

    def _manifest(self, hop: int, bindings: list[tuple[str, str]], embedded: bool,
                  parents: list[str]) -> dict:
        ingredients = [{"title": f"parent manifest {urn}", "format": "application/c2pa", "instance_id": urn,
                        "label": f"ing{i}", "relationship": "parentOf" if i == 0 else "componentOf"}
                       for i, urn in enumerate(parents)]
        if parents:
            actions = [{"action": "c2pa.opened", "parameters": {"ingredientIds": ["ing0"]}}]
            if len(parents) > 1:
                actions.append({"action": "c2pa.placed",
                                "parameters": {"ingredientIds": [f"ing{i}" for i in range(1, len(parents))]}})
        else:
            actions = [{"action": "c2pa.created", "digitalSourceType": DIGITAL_CAPTURE}]
        if embedded:
            actions.append({"action": "c2pa.watermarked"})
        assertions = [{"label": "c2pa.actions.v2", "data": {"actions": actions}},
                      {"label": HOP_LABEL, "data": {"hop": hop, "policy": self.policy, "parents": parents}}]
        for alg, value in bindings:
            assertions.append({"label": "c2pa.soft-binding",
                               "data": {"alg": alg, "blocks": [{"scope": {}, "value": value}]}})
        return {"claim_generator_info": [{"name": "multiwm", "version": "0.2"}],
                "title": f"{self.policy} image {self.image} hop {hop}",
                "ingredients": ingredients, "assertions": assertions}

    def sign(self, hop: int, asset: Image.Image, bindings: list[tuple[str, str]], embedded: bool,
             parent_hops: list[int]) -> str:
        """Sign hop's manifest; point every binding's registry entry at it. Returns the URN."""
        started = perf_counter()
        parents = [self.hop_urn[h] for h in parent_hops]
        builder = self.ctx.c2pa.Builder(self._manifest(hop, bindings, embedded, parents), self.ctx.context)
        out = io.BytesIO()
        store = builder.sign(self.ctx.signer, "image/png", io.BytesIO(png_bytes(asset)), out)
        builder.close()
        reader = self.ctx.c2pa.Reader("image/png", io.BytesIO(out.getvalue()), context=self.ctx.context)
        urn = json.loads(reader.json())["active_manifest"]
        reader.close()
        self.repository[urn] = bytes(store)
        self.hop_urn[hop] = urn
        for binding in bindings:
            self.registry[binding] = urn
        self.sign_seconds += perf_counter() - started
        return urn

    def recover(self, distributed: Image.Image, verified_bindings: list[tuple[str, str]], hops: int,
                h_chain_sim: float) -> C2paRecord:
        started = perf_counter()
        asset = png_bytes(distributed)
        roots = {self.registry[b] for b in verified_bindings if b in self.registry}
        seen_urns: set[str] = set()
        recovered: set[int] = set()
        codes: set[str] = set()
        invalid = 0
        stack = list(roots)
        while stack:
            urn = stack.pop()
            if urn in seen_urns or urn not in self.repository:
                continue
            seen_urns.add(urn)
            reader = self.ctx.c2pa.Reader("image/png", io.BytesIO(asset), manifest_data=self.repository[urn],
                                          context=self.ctx.context)
            store = json.loads(reader.json())
            reader.close()
            found = {v["code"] for v in store.get("validation_status", [])}
            codes |= found
            invalid += bool(found - EXPECTED_CODES)
            manifest = store["manifests"][store["active_manifest"]]
            data = next(a["data"] for a in manifest["assertions"] if a["label"] == HOP_LABEL)
            recovered.add(data["hop"])
            stack.extend(data["parents"])
            if self.policy == "multiwm" and data["parents"] and _soft_bindings(manifest) > _soft_bindings(self.example):
                self.example = manifest  # prefer a manifest carrying several soft bindings
        h_c2pa = len(recovered) / hops
        sizes = [len(s) for s in self.repository.values()]
        self.record = C2paRecord(self.policy, self.condition, self.image, hops, len(verified_bindings), len(roots),
                          len(recovered), h_c2pa, h_chain_sim, abs(h_c2pa - h_chain_sim) < 1e-9, len(seen_urns),
                          invalid, sorted(codes), sum(sizes) / len(sizes), self.sign_seconds,
                          perf_counter() - started)
        return self.record
