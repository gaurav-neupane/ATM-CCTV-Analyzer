import { useMutation, useQuery } from "@tanstack/react-query";
import { useState } from "react";
import { Link, useParams } from "react-router-dom";
import { get, post } from "../api/client";
import { AuthImg, FlagChips, fmtTime, GradeBadge, StatusChip } from "../components/face";
import { Badge, Button, buttonClass, Card, Drawer, Empty, ErrorBox, link, PageHeader, Spinner } from "../components/ui";

interface PersonFace {
  face_id: number;
  pts: number;
  wall_time: string | null;
  total: number;
  grade: "A" | "B" | "C";
  searchable: boolean;
  flags: string[];
  score: number | null;
  crop_url: string;
  aligned_url: string;
  frame_url: string | null;
}

interface PersonItem {
  track_id: number;
  track_no: number;
  source: string;
  t_start: number;
  t_end: number;
  segments: { t_start: number; t_end: number }[];
  indexed: boolean;
  has_embedding: boolean;
  body_url: string | null;
  merged_from: number[];
  note: string | null;
  faces: PersonFace[];
}

interface ClipPeopleOut {
  clip_id: string;
  case_id: string;
  orig_name: string;
  status: string;
  people: PersonItem[];
}

interface MatchItem {
  track_id: number;
  track_no: number;
  clip_id: string;
  clip_name: string;
  case_id: string;
  case_ref: string;
  case_title: string;
  same_clip: boolean;
  same_case: boolean;
  score: number;
  band: string;
  t_start: number;
  t_end: number;
  faces: PersonFace[];
}

interface MatchResultOut {
  track_id: number;
  clip_id: string;
  bands: Record<string, number>;
  calibrated: boolean;
  index_faces: number;
  index_templates: number;
  matches: MatchItem[];
}

function bandTone(band: string): "green" | "amber" | "red" | "neutral" {
  if (band === "strong") return "green";
  if (band === "possible") return "amber";
  if (band === "weak") return "neutral";
  return "neutral";
}

function fmtSegments(segments?: { t_start: number; t_end: number }[]): string {
  if (!Array.isArray(segments) || !segments.length) return "-";
  return segments.map((s) => `${fmtTime(s.t_start)}–${fmtTime(s.t_end)}`).join(", ");
}

export default function ClipPeople() {
  const { caseId = "", clipId = "" } = useParams();
  const [selectedPerson, setSelectedPerson] = useState<PersonItem | null>(null);
  const [matchResult, setMatchResult] = useState<MatchResultOut | null>(null);
  const [previewFace, setPreviewFace] = useState<{ person: PersonItem; face: PersonFace } | null>(null);

  const q = useQuery({
    queryKey: ["clip-people", clipId],
    queryFn: () => get<ClipPeopleOut>(`/clips/${clipId}/detected-people`),
    refetchInterval: (query) => {
      const st = query.state.data?.status;
      return st && !["indexed", "failed"].includes(st) ? 4000 : false;
    },
  });

  const matchMut = useMutation({
    mutationFn: (trackId: number) => post<MatchResultOut>(`/tracks/${trackId}/match`),
    onSuccess: (res) => setMatchResult(res),
  });

  const openMatch = (person: PersonItem) => {
    setSelectedPerson(person);
    setMatchResult(null);
    matchMut.mutate(person.track_id);
  };

  const data = q.data;
  const people = Array.isArray(data?.people) ? data.people : [];

  return (
    <div className="space-y-6">
      <PageHeader
        title={data?.orig_name || "Video People"}
        description={
          <div className="flex flex-wrap items-center gap-2 text-xs text-muted">
            <Link to={`/cases/${caseId}`} className={link}>
              ← Back to Case
            </Link>
            <span>·</span>
            {data?.status && <StatusChip status={data.status} />}
            {data && <span>{people.length} unique {people.length === 1 ? "person" : "people"} detected</span>}
          </div>
        }
        actions={
          <Link to={`/clips/${clipId}/setup`} className={buttonClass("outline", "sm")}>
            Clip Setup / Legacy
          </Link>
        }
      />

      {q.isLoading && <Spinner />}
      {q.error && <ErrorBox error={q.error} />}

      {data && !people.length && (
        <Card>
          <Empty>
            {["uploaded", "ingesting", "tracking", "tracked", "indexing"].includes(data.status || "")
              ? "Processing on Colab GPU... detected people will appear here automatically."
              : "No people detected in this video yet."}
          </Empty>
        </Card>
      )}

      {data && !!people.length && (
        <div className="grid grid-cols-1 gap-4 md:grid-cols-2 xl:grid-cols-3">
          {people.map((person, idx) => {
            const faces = Array.isArray(person.faces) ? person.faces : [];
            const mergedFrom = Array.isArray(person.merged_from) ? person.merged_from : [];
            const topFace = faces[0];
            const hasFace = !!topFace;
            return (
              <Card key={person.track_id} className="flex flex-col gap-3">
                <div className="flex items-start justify-between gap-2">
                  <div>
                    <div className="font-semibold text-fg">
                      Person #{idx + 1}{" "}
                      <span className="font-mono text-xs font-normal text-muted">(track {person.track_no})</span>
                    </div>
                    <div className="text-xs text-muted">{fmtSegments(person.segments)}</div>
                  </div>
                  <div className="flex flex-wrap justify-end gap-1">
                    {topFace && <GradeBadge grade={topFace.grade} total={topFace.total} />}
                    {mergedFrom.length > 0 && (
                      <Badge tone="accent">Merged {mergedFrom.length + 1}</Badge>
                    )}
                    {!hasFace && <Badge tone="amber">Body only</Badge>}
                  </div>
                </div>

                {/* Primary image: always shows either best face or body fallback crop */}
                <div className="flex gap-3">
                  <div className="h-32 w-28 shrink-0 overflow-hidden rounded-control border border-line bg-black">
                    {hasFace ? (
                      <AuthImg
                        path={topFace.crop_url}
                        className="h-full w-full cursor-pointer object-cover"
                        alt={`Person ${idx + 1} best face`}
                      />
                    ) : person.body_url ? (
                      <AuthImg
                        path={person.body_url}
                        className="h-full w-full object-cover"
                        alt={`Person ${idx + 1} body crop`}
                      />
                    ) : (
                      <div className="flex h-full items-center justify-center p-2 text-center text-[11px] text-muted">
                        No image saved
                      </div>
                    )}
                  </div>
                  <div className="flex min-w-0 flex-1 flex-col justify-between gap-2 text-xs">
                    <div className="space-y-1">
                      {hasFace ? (
                        <>
                          <div>
                            Best face: <b>{faces.length}</b> frame{faces.length === 1 ? "" : "s"} captured
                          </div>
                          {topFace.searchable ? (
                            <Badge tone="green">Searchable</Badge>
                          ) : (
                            <Badge tone="amber">Preview only</Badge>
                          )}
                          <FlagChips flags={topFace.flags} />
                        </>
                      ) : (
                        <div className="text-muted">
                          {person.note || "Face too small or occluded — showing full body crop."}
                        </div>
                      )}
                    </div>
                    <div>
                      <Button
                        size="sm"
                        disabled={!person.has_embedding}
                        onClick={() => openMatch(person)}
                        title={person.has_embedding ? "Search similar faces across all cases & videos" : "No searchable face embedding available"}
                      >
                        Run Face Match
                      </Button>
                    </div>
                  </div>
                </div>

                {/* Strip of all best face frames captured */}
                {faces.length > 0 && (
                  <div className="flex gap-2 overflow-x-auto pt-1">
                    {faces.map((f) => (
                      <button
                        key={f.face_id}
                        type="button"
                        onClick={() => setPreviewFace({ person, face: f })}
                        className="group relative h-16 w-16 shrink-0 overflow-hidden rounded-control border border-line bg-black hover:border-accent"
                        title={`Score ${f.total.toFixed(1)} (${f.grade}) at ${fmtTime(f.pts)}`}
                      >
                        <AuthImg path={f.aligned_url} className="h-full w-full object-cover" />
                        <span className="absolute bottom-0 right-0 rounded-tl bg-black/75 px-1 text-[10px] font-medium text-white">
                          {f.grade}
                        </span>
                      </button>
                    ))}
                  </div>
                )}
              </Card>
            );
          })}
        </div>
      )}

      {/* Face Preview Drawer */}
      <Drawer
        open={!!previewFace}
        onClose={() => setPreviewFace(null)}
        title={previewFace ? `Face #${previewFace.face.face_id} · ${fmtTime(previewFace.face.pts)}` : "Face"}
      >
        {previewFace && (
          <div className="space-y-4">
            {previewFace.face.frame_url && (
              <div className="overflow-hidden rounded-control border border-line bg-black">
                <AuthImg path={previewFace.face.frame_url} className="w-full object-contain" />
              </div>
            )}
            <div className="flex gap-4">
              <AuthImg path={previewFace.face.crop_url} className="max-h-48 rounded-control border border-line" />
              <AuthImg path={previewFace.face.aligned_url} className="h-28 w-28 rounded-control border border-line" />
            </div>
            <div className="flex flex-wrap items-center gap-2">
              <GradeBadge grade={previewFace.face.grade} total={previewFace.face.total} />
              {previewFace.face.searchable ? <Badge tone="green">Searchable</Badge> : <Badge tone="amber">Preview only</Badge>}
            </div>
            <FlagChips flags={previewFace.face.flags} />
          </div>
        )}
      </Drawer>

      {/* Run Face Match Results Drawer */}
      <Drawer
        open={!!selectedPerson}
        onClose={() => setSelectedPerson(null)}
        title={selectedPerson ? `Face Match Results · Track ${selectedPerson.track_no}` : "Face Match"}
      >
        <div className="space-y-4">
          {selectedPerson && selectedPerson.faces[0] && (
            <div className="flex items-center gap-3 rounded-control border border-line bg-raised/40 p-3">
              <AuthImg path={selectedPerson.faces[0].aligned_url} className="h-16 w-16 rounded-control border border-line" />
              <div className="text-xs">
                <div className="font-semibold text-fg">Query Person (track {selectedPerson.track_no})</div>
                <div className="text-muted">{fmtSegments(selectedPerson.segments)}</div>
                <div className="text-muted">Searched across all cases &amp; videos in Milvus Lite</div>
              </div>
            </div>
          )}

          {matchMut.isPending && <Spinner />}
          {matchMut.error && <ErrorBox error={matchMut.error} />}

          {matchResult && !matchResult.matches.length && (
            <Empty>No similar faces found in the database yet (searched {matchResult.index_faces} faces / {matchResult.index_templates} tracks).</Empty>
          )}

          {matchResult && !!matchResult.matches.length && (
            <ul className="space-y-3">
              {matchResult.matches.map((m) => (
                <li key={m.track_id} className="rounded-control border border-line bg-raised/30 p-3">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="min-w-0">
                      <Link to={`/cases/${m.case_id}/clips/${m.clip_id}`} className={`${link} font-medium`}>
                        {m.case_ref ? `${m.case_ref} — ` : ""}{m.clip_name}
                      </Link>
                      <div className="text-xs text-muted">
                        Track {m.track_no} · {fmtTime(m.t_start)}–{fmtTime(m.t_end)}
                        {m.same_clip ? " · same video" : m.same_case ? " · same case" : " · different case"}
                      </div>
                    </div>
                    <div className="flex items-center gap-2">
                      <Badge tone={bandTone(m.band)}>{m.band}</Badge>
                      <span className="font-mono text-sm font-semibold">{(m.score * 100).toFixed(1)}%</span>
                    </div>
                  </div>
                  {!!m.faces.length && (
                    <div className="mt-2 flex gap-2 overflow-x-auto">
                      {m.faces.map((mf) => (
                        <div key={mf.face_id} className="relative h-16 w-16 shrink-0 overflow-hidden rounded-control border border-line bg-black">
                          <AuthImg path={mf.aligned_url} className="h-full w-full object-cover" />
                          {mf.score !== null && (
                            <span className="absolute bottom-0 right-0 rounded-tl bg-black/75 px-1 text-[10px] text-white">
                              {(mf.score * 100).toFixed(0)}%
                            </span>
                          )}
                        </div>
                      ))}
                    </div>
                  )}
                </li>
              ))}
            </ul>
          )}
        </div>
      </Drawer>
    </div>
  );
}
