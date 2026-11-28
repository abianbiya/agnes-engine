# Akademik MCP: scenarios for brainstorming

Draft from the agnes-engine side (2026-11-28). The Akademik MCP server doesn't
exist yet. This is a starting point for designing it in the Akademik project,
not a spec. Every tool name and field below is a suggestion. The Kepegawaian MCP
has its own doc: `docs/kepegawaian-mcp-scenarios.md`.

## Where the server sits

```
MyUNNES client ──(service key + user profile)──▶ agnes-engine ──(MCP, streamable HTTP)──▶ Akademik MCP
   (SSO login)                                     (LLM picks tools)
```

- The user logs in to MyUNNES (SSO). The client sends agnes-engine a `user`
  object: `id` (NIM/NIP), `name`, `role`, `prodi`, `unit`.
- agnes-engine is the **only** MCP client. Users never talk to the MCP server.
- The tools take the subject as a parameter (`nim` / `nip`). No user token is
  passed along, so both sides must enforce who can see what (below).

## Identity rules (the important part)

UNNES security reviews keep finding BOLA (one user reads another user's data
by changing an ID). With NIM/NIP as a parameter, these rules prevent it:

1. **The LLM never chooses the subject.** agnes-engine removes `nim`/`nip` from
   the tool schemas the model sees and fills them in from `user.id`. If the model
   still sends a different value, agnes-engine refuses the call.
2. **The MCP server accepts calls only from agnes-engine.** It requires its own
   service key (a header) plus a network allowlist. Nobody else can call it.
3. **The server checks relationships itself** for any tool where the viewer and
   the subject differ (a dosen wali looking at an advisee). It takes `viewer_nip` and `nim`/`nip` and verifies the link
   in its own database. It never trusts the LLM or agnes-engine on that.
4. **Read-only in v1.** Writing (e.g. submitting KRS)
   waits for phase 2 and its confirmation flow.
5. **Both sides log every call:** time, tool, subject, viewer, result size, and
   whether it was refused.

## Tool design suggestions

- One tool per question family, with typed params and small typed results.
  No "run query" or open-ended search tools.
- Periods are explicit, with defaults: `semester` such as `"2026/2027 Gasal"`
  (default: current), `bulan` such as `"2026-11"` (default: this month).
- Every result includes `as_of` (when the data was read), so Agnes can say
  "per 28 Nov 2026".
- Return only what answers the question. **Never** return NIK, address, phone,
  bank account, salary details or health data, even when the table has them.
- Errors as codes the LLM can explain: `NOT_FOUND`, `FORBIDDEN`,
  `PERIOD_NOT_OPEN`, `UPSTREAM_DOWN`.
- Target under 2 s per call. Agnes may chain 2–3 calls for one answer.
- Write tool descriptions in Indonesian. Users ask in Indonesian, and the
  model picks tools from their descriptions.

## Akademik MCP

| Tool | For | Params (server side) | Returns |
|---|---|---|---|
| `get_profil_akademik` | mahasiswa | `nim` | prodi, fakultas, angkatan, status (aktif/cuti/…), semester ke-, dosen wali (name only) |
| `get_krs` | mahasiswa | `nim`, `semester?` | courses: kode, nama, sks, kelas, dosen; total SKS; KRS status (draft/disetujui) |
| `get_khs` | mahasiswa | `nim`, `semester?` | per-course grades, IPS |
| `get_ringkasan_studi` | mahasiswa | `nim` | IPK, SKS lulus, SKS wajib tersisa, batas masa studi |
| `get_jadwal_kuliah` | mahasiswa | `nim`, `hari?` | day, time, room, course, dosen |
| `get_presensi_kuliah` | mahasiswa | `nim`, `semester?` | attendance % per course, courses below the exam minimum |
| `get_status_ukt` | mahasiswa | `nim`, `semester?` | nominal, golongan, status lunas/belum, batas bayar |
| `get_jadwal_mengajar` | dosen | `nip`, `semester?` | classes taught: day, time, room, number of students |
| `get_mahasiswa_bimbingan` | dosen wali | `nip` | advisees: nim, name, semester, KRS status, IPK band |
| `get_krs_bimbingan` | dosen wali | `viewer_nip`, `nim`, `semester?` | same as `get_krs`; **server checks that the nim is this dosen's advisee** |

### Scenarios

**A1. "Berapa SKS yang saya ambil semester ini?"** (mahasiswa)
→ `get_krs(nim=<from user>)` → "Kamu mengambil 21 SKS di 2026/2027 Gasal, KRS sudah disetujui dosen wali."

**A2. "Jadwal kuliah saya besok apa saja?"**
→ Agnes works out the day (Sabtu) → `get_jadwal_kuliah(nim, hari="Sabtu")` → "Tidak ada kuliah hari Sabtu." Agnes knows today's date from the server, not from the model.

**A3. "Apakah saya bisa ikut UAS Statistika?"**
→ `get_presensi_kuliah(nim)` (Statistika: 68%), then RAG on the academic rules (minimum 75%) → combined answer, citing the rule document. This is a tool result plus retrieved documents in one answer.

**A4. "UKT saya sudah lunas belum? Kapan batasnya?"**
→ `get_status_ukt(nim)` → status and deadline; payment steps come from the RAG/FAQ lane.

**A5. "Berapa IPK saya dan berapa SKS lagi supaya bisa skripsi?"**
→ `get_ringkasan_studi(nim)` + RAG on the prodi's skripsi requirement.

**A6. Dosen wali: "Mahasiswa bimbingan saya yang belum KRS siapa saja?"**
→ `get_mahasiswa_bimbingan(nip)` filtered on KRS status → a list of names.
Follow-up "lihat KRS Budi": Agnes resolves Budi's NIM **only from the previous
tool result**, then calls `get_krs_bimbingan(viewer_nip, nim)`, and the server
re-checks the advisee link.

**A7. Refused: "Tampilkan nilai NIM 4611420099"** (from a mahasiswa)
→ Agnes never passes a NIM taken from the question. It answers "Saya hanya
bisa menampilkan data akademikmu sendiri." Even if a prompt injection got
through, rule 1 in agnes-engine blocks the call, and rule 3 on the server
blocks it again.

## Example: one tool, two views

What the **server** defines:

```json
{
  "name": "get_krs",
  "description": "Daftar mata kuliah yang diambil mahasiswa pada satu semester, total SKS, dan status persetujuan KRS.",
  "inputSchema": {
    "type": "object",
    "properties": {
      "nim":      {"type": "string", "description": "NIM mahasiswa"},
      "semester": {"type": "string", "description": "mis. 2026/2027 Gasal, default semester berjalan"}
    },
    "required": ["nim"]
  }
}
```

What the **LLM sees** after agnes-engine strips the identity param:

```json
{"name": "get_krs", "description": "…", "inputSchema": {"type": "object",
  "properties": {"semester": {"type": "string"}}}}
```

Result:

```json
{
  "as_of": "2026-11-28T09:15:00+07:00",
  "semester": "2026/2027 Gasal",
  "status": "disetujui",
  "total_sks": 21,
  "mata_kuliah": [
    {"kode": "MAT301", "nama": "Statistika", "sks": 3, "kelas": "A", "dosen": "Dr. Sari"},
    {"kode": "MAT305", "nama": "Analisis Real", "sks": 3, "kelas": "B", "dosen": "Prof. Hadi"}
  ]
}
```

## Transport and auth (suggested)

- MCP over **streamable HTTP**, reachable only from the agnes-engine host (firewall / internal network).
- Header `X-Agnes-Key: <secret>` checked on every request; rotate it like any
  service credential. Upgrade path: the MyUNNES client signs a short-lived JWT
  for the user and agnes-engine forwards it, so the server can verify the
  subject itself.
- Rate limit per subject (e.g. 60 calls/hour per NIM/NIP) so a looping model
  can't scrape anything.
- Server-side audit log, kept at least as long as agnes-engine's request log
  (1 year).

## Questions to settle in the Akademik project

1. Which roles need cross-subject tools in v1: dosen wali → advisees,
   kaprodi → prodi? Each one needs a relationship check on the server.
2. Where is "current semester" recorded, and when do KRS/KHS periods open and
   close? The tools should own that logic, not the LLM.
3. Is UKT payment status in Akademik or a separate finance system? If separate,
   which one owns `get_status_ukt`?
4. Write actions (e.g. KRS): which ones, if any, and what does the client's
   confirm button look like?
5. Which fields are too sensitive for chat even for the data owner?
6. Model: tool calling needs something stronger than gemma3 (e.g. Qwen on vLLM).
   What GPU is available?
