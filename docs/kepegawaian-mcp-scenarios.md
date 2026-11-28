# Kepegawaian MCP: scenarios for brainstorming

Draft from the agnes-engine side (2026-11-28). The Kepegawaian MCP server doesn't
exist yet. This is a starting point for designing it in the Kepegawaian project,
not a spec. Every tool name and field below is a suggestion. The Akademik MCP
has its own doc: `docs/akademik-mcp-scenarios.md`.

## Where the server sits

```
MyUNNES client ──(service key + user profile)──▶ agnes-engine ──(MCP, streamable HTTP)──▶ Kepegawaian MCP
   (SSO login)                                     (LLM picks tools)
```

- The user logs in to MyUNNES (SSO). The client sends agnes-engine a `user`
  object: `id` (NIM/NIP), `name`, `role`, `prodi`, `unit`.
- agnes-engine is the **only** MCP client. Users never talk to the MCP server.
- The tools take the subject as a parameter (`nip`). No user token is
  passed along, so both sides must enforce who can see what (below).

## Identity rules (the important part)

UNNES security reviews keep finding BOLA (one user reads another user's data
by changing an ID). With NIP as a parameter, these rules prevent it:

1. **The LLM never chooses the subject.** agnes-engine removes `nip` from
   the tool schemas the model sees and fills them in from `user.id`. If the model
   still sends a different value, agnes-engine refuses the call.
2. **The MCP server accepts calls only from agnes-engine.** It requires its own
   service key (a header) plus a network allowlist. Nobody else can call it.
3. **The server checks relationships itself** for any tool where the viewer and
   the subject differ (an atasan looking at a staff member). It takes
   `viewer_nip` and `nip` and verifies the link
   in its own database. It never trusts the LLM or agnes-engine on that.
4. **Read-only in v1.** Writing (submitting a logbook entry, requesting leave)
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

## Kepegawaian MCP

For dosen and tendik. `nip` is always the logged-in employee unless the tool
says otherwise.

| Tool | Params (server side) | Returns |
|---|---|---|
| `get_presensi_pegawai` | `nip`, `bulan?` | monthly summary: hadir, terlambat (count + total minutes), pulang cepat, izin, sakit, cuti, dinas luar, tanpa keterangan; days missing a check-in/out |
| `get_presensi_harian` | `nip`, `tanggal` | check-in and check-out times, status, location/source (if the app records it) |
| `get_logbook` | `nip`, `dari`, `sampai` | entries: date, activity, output, duration, verification status (draft/diajukan/disetujui/ditolak + note) |
| `get_ringkasan_logbook` | `nip`, `bulan?` | entries filled vs working days, workdays with no entry, rejected entries pending revision |
| `get_rincian_tugas` | `nip` | position, unit, atasan langsung (name), list of uraian tugas with target/output per task |
| `get_sisa_cuti` | `nip`, `tahun?` | leave entitlement, used, remaining, pending requests |
| `get_presensi_bawahan` (phase 2) | `viewer_nip`, `bulan?` | summary per direct report; **server checks that viewer_nip is their atasan** |

### Scenarios

**K1. "Bulan ini saya sudah terlambat berapa kali?"** (tendik)
→ `get_presensi_pegawai(nip, bulan="2026-11")` → "4 kali, total 37 menit. Tanggal 3, 10, 17, 24 November."

**K2. "Kemarin saya lupa absen pulang, apa yang harus saya lakukan?"**
→ `get_presensi_harian(nip, tanggal=<yesterday>)` confirms the missing check-out,
then RAG on the correction procedure (SOP/peraturan presensi) → steps plus the
form/link.

**K3. "Logbook minggu ini sudah lengkap belum?"**
→ `get_ringkasan_logbook(nip)` or `get_logbook(nip, dari, sampai)` → "Rabu
dan Kamis belum diisi; 1 entri ditolak atasan: 'lengkapi output kegiatan'."

**K4. "Apa saja rincian tugas saya?" / "Tugas saya yang berkaitan dengan pengelolaan arsip?"**
→ `get_rincian_tugas(nip)` → the list, or the matching tasks with their targets.

**K5. "Buatkan draft logbook hari ini: rapat koordinasi PMB dan rekap data pendaftar."**
→ `get_rincian_tugas(nip)` so the draft maps each activity to a uraian tugas →
Agnes **shows a draft** in chat. v1 stops there and the user copies it in.
Phase 2: `submit_logbook_draft` saves it as *draft* (never *diajukan*), and only
after the user presses a confirm button in the MyUNNES client, not because the
model says "yes".

**K6. "Sisa cuti tahunan saya berapa?"**
→ `get_sisa_cuti(nip)` + RAG on the leave rules for how to apply.

**K7. Dosen: "Jadwal mengajar saya minggu ini dan presensi saya bulan ini."**
→ two servers in one answer: Akademik `get_jadwal_mengajar` (see the Akademik
doc) + Kepegawaian `get_presensi_pegawai`. Agnes merges them; neither server
needs to know about the other.

**K8. Refused: "Berapa kali Pak Andi terlambat bulan ini?"** (from a peer)
→ there's no tool that takes someone else's NIP in v1, so Agnes says it can only
show the user's own data. In phase 2 an atasan gets `get_presensi_bawahan`,
and the hierarchy check lives in the Kepegawaian database.

## Example: one tool, two views

What the **server** defines:

```json
{
  "name": "get_presensi_pegawai",
  "description": "Rekap presensi bulanan pegawai: hadir, terlambat, pulang cepat, izin, sakit, cuti, tanpa keterangan.",
  "inputSchema": {
    "type": "object",
    "properties": {
      "nip":   {"type": "string", "description": "NIP pegawai"},
      "bulan": {"type": "string", "pattern": "^\\d{4}-\\d{2}$", "description": "YYYY-MM, default bulan ini"}
    },
    "required": ["nip"]
  }
}
```

What the **LLM sees** after agnes-engine strips the identity param:

```json
{"name": "get_presensi_pegawai", "description": "…", "inputSchema": {"type": "object",
  "properties": {"bulan": {"type": "string", "pattern": "^\\d{4}-\\d{2}$"}}}}
```

Result:

```json
{
  "as_of": "2026-11-28T09:15:00+07:00",
  "bulan": "2026-11",
  "hari_kerja": 20,
  "hadir": 18,
  "terlambat": {"kali": 4, "menit": 37, "tanggal": ["2026-11-03", "2026-11-10", "2026-11-17", "2026-11-24"]},
  "pulang_cepat": 0,
  "izin": 1, "sakit": 0, "cuti": 1, "dinas_luar": 0, "tanpa_keterangan": 0,
  "tanpa_absen_pulang": ["2026-11-27"]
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

## Questions to settle in the Kepegawaian project

1. Which roles need cross-subject tools in v1: atasan → bawahan, pimpinan
   unit → unit? Each one needs a relationship check on the server.
2. Where are "working days" recorded (holidays, cuti bersama)? The tools
   should own that logic, not the LLM.
3. Is the logbook verified by the atasan in the same app? If so, return the
   verification status and note, since that's what users ask about most.
4. Does rincian tugas come from SKP/Anjab data, and how often does it change?
5. Write actions (logbook draft, cuti request): which ones, and what does the
   client's confirm button look like?
6. Which fields are too sensitive for chat even for the data owner (for example
   tunjangan/penghasilan)?
7. Model: tool calling needs something stronger than gemma3 (e.g. Qwen on vLLM).
   What GPU is available?
