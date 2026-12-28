import { useMutation } from "@tanstack/react-query";
import { useEffect } from "react";
import { Link } from "react-router-dom";
import { post } from "../api/client";
import { AuthImg, fmtTime } from "./face";
import { Badge, Drawer, Empty, ErrorBox, link, Spinner } from "./ui";

export interface PersonFace {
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

export interface DetectedPerson {
  track_id: number;
  track_no: number;
  clip_id: string;
  clip_name: string;
  source: string;
  t_start: number;
  t_end: number;
  segments: { t_start: number; t_end: number }[];
  indexed: boolean;
  has_embedding: boolean;
  low_quality_query?: boolean;
  outside_zone?: boolean;
  outside_reason?: string;
  inside_atm_score?: number | null;
  possible_duplicates?: { track_no: number; face_sim: number }[];
  body_url: string | null;
  body_frame_url?: string | null;
  head_url?: string | null;
  head_frame_url?: string | null;
  frame_url?: string | null;
  frame_pts?: number | null;
  merged_from: number[];
  note: string | null;
  faces: PersonFace[];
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

export function fmtSegments(segments?: { t_start: number; t_end: number }[]): string {
  if (!Array.isArray(segments) || !segments.length) return "-";
  return segments.map((s) => `${fmtTime(s.t_start)}–${fmtTime(s.t_end)}`).join(", ");
}

function bandTone(band: string): "green" | "amber" | "red" | "neutral" {
  if (band === "strong") return "green";
  if (band === "possible") return "amber";
  return "neutral";
}

export function FaceMatchDrawer({ person, onClose }: { person: DetectedPerson | null; onClose: () => void }) {
  const matchMut = useMutation({
    mutationFn: (trackId: number) => post<MatchResultOut>(`/tracks/${trackId}/match`),
  });

  useEffect(() => {
    if (person) {
      matchMut.reset();
      matchMut.mutate(person.track_id);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [person?.track_id]);

  const topFace = person?.faces?.[0];
  const res = matchMut.data;
  const matches = Array.isArray(res?.matches) ? res.matches : [];

  return (
    <Drawer
      open={!!person}
      onClose={onClose}
      title={person ? `Face Match Results · ${person.clip_name} (track ${person.track_no})` : "Face Match"}
    >
      <div className="space-y-4">
        {person && (
          <div className="flex items-center gap-3 rounded-control border border-line bg-raised/40 p-3">
            {topFace ? (
              <AuthImg path={topFace.aligned_url} className="h-16 w-16 rounded-control border border-line" />
            ) : person.body_url ? (
              <AuthImg path={person.body_url} className="h-16 w-16 rounded-control border border-line object-cover" />
            ) : null}
            <div className="space-y-0.5 text-xs">
              <div className="font-semibold text-fg">
                {person.clip_name} · Track {person.track_no}
              </div>
              <div className="text-muted">{fmtSegments(person.segments)}</div>
              <div className="flex flex-wrap items-center gap-1.5 text-muted">
                <span>Searching across all cases &amp; videos</span>
                {person.low_quality_query && <Badge tone="amber">Low-quality query</Badge>}
              </div>
            </div>
          </div>
        )}

        {matchMut.isPending && <Spinner />}
        {matchMut.error && <ErrorBox error={matchMut.error} />}

        {res && !matches.length && (
          <Empty>
            No similar faces found in other videos/cases yet (searched {res.index_faces} faces / {res.index_templates} tracks).
          </Empty>
        )}

        {res && !!matches.length && (
          <ul className="space-y-3">
            {matches.map((m) => (
              <li key={m.track_id} className="rounded-control border border-line bg-raised/30 p-3">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="min-w-0">
                    <Link to={`/cases/${m.case_id}/clips/${m.clip_id}`} className={`${link} font-medium`} onClick={onClose}>
                      {m.case_ref ? `${m.case_ref} — ` : ""}
                      {m.clip_name}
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
                {Array.isArray(m.faces) && !!m.faces.length && (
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
  );
}
