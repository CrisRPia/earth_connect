export function canonicalPoint<Body extends string>({
  body,
  latitude,
  longitude,
}: {
  body: Body
  latitude: number
  longitude: number
}) {
  latitude = Math.fround(latitude) || 0
  longitude = Math.fround(longitude) || 0
  return { body, latitude, longitude: Math.abs(latitude) === 90 ? 0 : longitude === 180 ? -180 : longitude }
}
