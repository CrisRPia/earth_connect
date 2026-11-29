import { openDB, type DBSchema, type IDBPDatabase, type OpenDBCallbacks } from 'idb'

export function openWorkspaceDatabase<Schema extends DBSchema>(
  name: string,
  upgrade: OpenDBCallbacks<Schema>['upgrade'],
  { blocking, terminated }: Pick<OpenDBCallbacks<Schema>, 'blocking' | 'terminated'> = {},
): Promise<IDBPDatabase<Schema> | undefined> {
  try {
    if (typeof indexedDB === 'undefined') return Promise.resolve(undefined)
  } catch {
    return Promise.resolve(undefined)
  }
  return new Promise(resolve => {
    let db: IDBPDatabase<Schema> | undefined
    let wasBlocked = false
    try {
      void openDB<Schema>(name, 1, {
        upgrade,
        blocked() {
          // Continue without storage while another tab holds the old version.
          wasBlocked = true
          resolve(undefined)
        },
        blocking(...args) {
          db?.close()
          if (!wasBlocked) blocking?.(...args)
        },
        terminated() {
          if (!wasBlocked) terminated?.()
        },
      }).then(
        opened => {
          if (wasBlocked) opened.close()
          else {
            db = opened
            resolve(db)
          }
        },
        () => resolve(undefined),
      )
    } catch {
      resolve(undefined)
    }
  })
}
